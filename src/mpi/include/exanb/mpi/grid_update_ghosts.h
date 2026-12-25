/*
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
*/

#pragma once

#include <mpi.h>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <sstream>

#include <onika/cuda/stl_adaptors.h>
#include <onika/cuda/cuda_context.h>
#include <onika/math/basic_types_stream.h>
#include <onika/mpi/data_types.h>
#include <onika/parallel/block_parallel_for.h>
#include <onika/soatl/field_id_tuple_utils.h>
#include <onika/soatl/field_tuple.h>

#include <exanb/core/check_particles_inside_cell.h>
#include <exanb/core/domain.h>
#include <exanb/core/grid.h>
#include <exanb/core/grid_particle_field_accessor.h>
#include <exanb/core/particle_id_codec.h>

#include <exanb/grid_cell_particles/grid_cell_values.h>

#include <exanb/mpi/ghosts_comm_scheme.h>
#include <exanb/mpi/update_ghost_config.h>
#include <exanb/mpi/update_ghosts_comm_manager.h>

namespace exanb
{

  /*
  Diagnostic, off by default : EXANB_GHOST_UPDATE_TIMERS=<n> prints, every n calls of each instantiation of
  grid_update_ghosts (one per set of updated fields and direction), the mean host wall time in ms of its sections :
  setup (buffers and functors), pack (kernel, copy to the staging buffer and wait), send (MPI_Irecv and MPI_Isend),
  recv (wait for the messages), unpack (copy from the staging buffer, kernel and wait).
  */
  struct GhostUpdateTimers
  {
    static inline long period()
    {
      static const long n = []() -> long { const char* e = std::getenv("EXANB_GHOST_UPDATE_TIMERS"); return ( e != nullptr ) ? std::atol(e) : 0; }();
      return n;
    }
    double m_t[5] = {0.,0.,0.,0.,0.};
    long m_calls = 0;
    std::chrono::steady_clock::time_point m_last;
    inline void start() { if( period() > 0 ) m_last = std::chrono::steady_clock::now(); }
    inline void tick(int i)
    {
      if( period() > 0 )
      {
        const auto now = std::chrono::steady_clock::now();
        m_t[i] += std::chrono::duration<double,std::milli>( now - m_last ).count();
        m_last = now;
      }
    }
    inline void end(int rank, size_t particle_bytes, size_t send_bytes, size_t recv_bytes, bool to_ghost)
    {
      if( period() > 0 && ( ++m_calls ) == period() )
      {
        std::ostringstream oss;
        oss << "GHOSTSTAGE rank " << rank << ( to_ghost ? " to_ghost" : " from_ghost" ) << " bytes/particle " << particle_bytes << " send_buf " << send_bytes << " recv_buf " << recv_bytes
            << " ms per call over " << m_calls << " calls: setup " << m_t[0]/m_calls << " pack " << m_t[1]/m_calls << " send " << m_t[2]/m_calls
            << " recv " << m_t[3]/m_calls << " unpack " << m_t[4]/m_calls << " total " << (m_t[0]+m_t[1]+m_t[2]+m_t[3]+m_t[4])/m_calls << "\n";
        std::cout << oss.str() << std::flush;
        m_calls = 0;
        for(auto & x : m_t) x = 0.;
      }
    }
  };

  /*
  This function updates some or all of the particle fields in ghost particles (i.e particles in surrounding ghost cells)
  This done following a previously computed communication scheme that tells wich cell/particle goes to which neighbor MPI process.
  Communication consists of asynchronous MPI sends and receives, as well as packing and unpacking of data messages.
  Executes roughly as follows :
  1. parallel pack messages to be sent (optionally using GPU)
  2. asynchronous sends messages
  3. launch asynchronous receives
  4. while packets to be received, wait for some message tio be received
      4.a asynchronous, parallel unpack received message (optionally used the GPU)
      4.a.2 resize cell if ghost particles are created for the first time
      4.b free send messages resources as acknowledgements for sent messages are received
  options :
  staging_buffer option requires to perform a CPU copy to a CPU allocated buffer of messages to be sent and received messages to be unpacked, in case of a non GPU-Aware MPi implementation
  serialize_pack_sends requires to wait until all send packets are filled before starting to send the first one
  gpu_packing allows pack/unpack operations to execute on the GPU
  batch_partners packs (resp. unpacks) messages of all partners with a single parallel operation, instead of one per partner
  */
  template <class LDBGT, class GridT, class UpdateGhostsScratchT, class PECFuncT, class PEQFuncT, class FieldAccTupleT, bool CreateParticles = false> static inline void grid_update_ghosts(LDBGT &ldbg, MPI_Comm comm, GhostCommunicationScheme &comm_scheme, GridT *gridp, const Domain &domain, GridCellValues *grid_cell_values, UpdateGhostsScratchT &ghost_comm_buffers, const PECFuncT &parallel_execution_context, const PEQFuncT &parallel_execution_queue, const FieldAccTupleT &update_fields, const UpdateGhostConfig &config, std::integral_constant<bool, CreateParticles> create_cell_particles = {}, bool operator_gpu_enabled = true)
  {
    auto [alloc_on_device, comm_tag, gpu_buffer_pack, async_buffer_pack, staging_buffer, serialize_pack_send, wait_all, batch_partners] = config;

    // The message buffers must live where the pack and unpack kernels run. Operators may get their configuration directly from the
    // input file, without going through the operator update_ghost_config : the device is then not set yet, and kernels running on the
    // GPU would write to host memory (memory fault without unified memory). An operator that does not use the GPU packs on the CPU.
    auto * const cuda_ctx = onika::cuda::CudaContext::default_cuda_ctx();
    if (!operator_gpu_enabled || cuda_ctx == nullptr || !cuda_ctx->has_devices() || !onika::cuda::CudaContext::global_gpu_enable())
      gpu_buffer_pack = false;
    if (!gpu_buffer_pack)
    {
      alloc_on_device = nullptr;
      staging_buffer = false;
    }
    else if (alloc_on_device == nullptr)
    {
      alloc_on_device = &(cuda_ctx->m_devices[0]);
    }

    const bool has_opt_field = field_tuple_contains_optional_field(update_fields);
    const bool has_field_span = field_tuple_contains_field_span(update_fields);
    using GridCellValueType = typename GridCellValues::GridCellValueType;
    using CellParticlesAllocator = typename GridT::CellParticlesAllocator;
    //    using CellParticlesUpdateData = typename UpdateGhostsUtils::GhostCellParticlesUpdateData;

    static_assert(sizeof(uint8_t) == 1, "uint8_t is not a byte");

    using CellsAccessorT = std::remove_cv_t<std::remove_reference_t<decltype(gridp->cells_accessor())>>;
    using onika::parallel::block_parallel_for;

    if (create_cell_particles && gridp == nullptr)
    {
      fatal_error() << "request for ghost particle creation while null grid passed in" << std::endl;
    }

    static const CellParticlesAllocator default_cell_allocator(onika::memory::DefaultAllocator{onika::memory::CUDA_FALLBACK_ALLOC_POLICY});
    const size_t sizeof_ParticleTuple = onika::soatl::field_id_tuple_size_bytes(update_fields);

    int nprocs = 1;
    int rank = 0;
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &rank);

    const size_t ghost_layers = (gridp != nullptr) ? gridp->ghost_layers() : ((grid_cell_values != nullptr) ? grid_cell_values->ghost_layers() : 0);
    const IJK grid_dims = (gridp != nullptr) ? gridp->dimension() : ((grid_cell_values != nullptr) ? grid_cell_values->grid_dims() : IJK{0, 0, 0});
    const IJK grid_domain_offset = (gridp != nullptr) ? gridp->offset() : ((grid_cell_values != nullptr) ? grid_cell_values->grid_offset() : IJK{0, 0, 0});
    double cell_size = domain.cell_size();
    const Vec3d grid_start_position = domain.origin() + (grid_domain_offset * cell_size);
    const size_t n_cells = (gridp != nullptr) ? gridp->number_of_cells() : ((grid_cell_values != nullptr) ? grid_cell_values->number_of_cells() : 0);

    if (gridp != nullptr)
    {
      assert(n_cells == gridp->number_of_cells());
      assert(ghost_layers == gridp->ghost_layers());
      assert(grid_dims == gridp->dimension());
      assert(grid_domain_offset == gridp->offset());
      assert(grid_start_position == gridp->cell_position({0, 0, 0}));
    }
    if (grid_cell_values != nullptr)
    {
      assert(n_cells == grid_cell_values->number_of_cells());
      assert(ghost_layers == grid_cell_values->ghost_layers());
      assert(grid_dims == grid_cell_values->grid_dims());
      assert(grid_domain_offset == grid_cell_values->grid_offset());
    }
    ldbg << "grid_update_ghosts : n_cells=" << n_cells << ", ghost_layers=" << ghost_layers << ", grid_dims=" << grid_dims << ", grid_domain_offset=" << grid_domain_offset << ", grid_start_position=" << grid_start_position << ", cell_size=" << cell_size << ", sizeof_ParticleTuple=" << sizeof_ParticleTuple << ", gpu_buffer_pack=" << gpu_buffer_pack << ", has_opt_field=" << has_opt_field << ", has_field_span=" << has_field_span << std::endl;

    // the host cells table is only needed to resize the cells that receive new particles
    decltype(gridp->cells()) cells = nullptr;
    if (gridp != nullptr && create_cell_particles)
      cells = gridp->cells();
    const auto & cell_allocator = (gridp != nullptr) ? gridp->cell_allocator() : default_cell_allocator;
    const GhostBoundaryModifier ghost_boundary = {domain.origin(), domain.extent()};

    // per cell scalar values, if any
    GridCellValueType *cell_scalars = nullptr;
    unsigned int cell_scalar_components = 0;
    if( grid_cell_values != nullptr  )
    {
      cell_scalar_components = grid_cell_values->components();
      if( cell_scalar_components > 0 )
      {
        assert( grid_cell_values->data().size() == n_cells * cell_scalar_components );
        cell_scalars = grid_cell_values->data().data();
      }
    }
    if (cell_scalars)
    {
      ldbg << "update ghost cell values with " << cell_scalar_components << " components" << std::endl;
    }
    else
    {
      cell_scalar_components = 0;
    }

    CellsAccessorT cells_accessor = {nullptr, nullptr};
    if (gridp != nullptr)
    {
      // pack and unpack kernels running on the device get device memory addresses of the particle arrays, when
      // available. Not when particles are created : cells are then resized by host code during the update.
      const bool gpu_cells = gpu_buffer_pack && operator_gpu_enabled && !create_cell_particles
                          && onika::cuda::CudaContext::default_cuda_ctx() != nullptr && onika::cuda::CudaContext::default_cuda_ctx()->has_devices();
      cells_accessor = gridp->kernel_cells_accessor(gpu_cells);
    }

    // batch tables live where functors execute. packing on GPU without device side buffers is not supported in batch mode
    if (gpu_buffer_pack && alloc_on_device == nullptr)
      batch_partners = false;

    static GhostUpdateTimers s_timers; // one per instantiation
    s_timers.start();

    // ***************** send/receive buffers resize ******************
    ghost_comm_buffers.update_from_comm_scheme(rank, comm_scheme, ghost_comm_buffers, cells_accessor, cell_scalars, cell_scalar_components, update_fields, ghost_boundary, alloc_on_device, staging_buffer, async_buffer_pack, batch_partners, gpu_buffer_pack);
    ghost_comm_buffers.reactivate_requests();

    // ***************** resize cells if needed ******************
    ghost_comm_buffers.resize_received_cells(cells, cell_allocator, create_cell_particles);

    s_timers.tick(0);

    // ***************** send bufer packing start ******************
    // uint8_t* send_buf_ptr = ghost_comm_buffers.mpi_send_buffer();
    int active_send_packs = ghost_comm_buffers.start_pack_functors(parallel_execution_queue, parallel_execution_context, rank, gpu_buffer_pack);

    // number of flying messages
    int active_sends = 0;
    int active_recvs = 0;
    [[maybe_unused]] int request_count = 0;

    // ***************** async receive start ******************
    request_count = active_recvs = ghost_comm_buffers.start_mpi_receives(comm, comm_tag, rank);

    // ***************** initiate buffer sends ******************
    // when all partners are packed at once, there is nothing to gain from sending messages as they are ready
    const bool wait_pack_end = serialize_pack_send || batch_partners;
    if (wait_pack_end)
      parallel_execution_queue().wait();
    s_timers.tick(1);
    while (active_sends < active_send_packs)
    {
      active_sends += ghost_comm_buffers.start_ready_mpi_sends(parallel_execution_queue, comm, comm_tag, rank, wait_pack_end);
    }
    request_count += active_sends;

    assert(ghost_comm_buffers.number_of_requests() == request_count);
    assert(ghost_comm_buffers.number_of_requests() == (active_sends + active_recvs));
    ldbg << "UpdateGhosts : total active requests = " << ghost_comm_buffers.number_of_requests() << std::endl;

    s_timers.tick(2);

    // manage loopback communication : decode packet directly from sendbuffer without actually receiving it
    size_t ghost_cells_self = 0;
    if (ghost_comm_buffers.send_info(rank).buffer_size > 0 || ghost_comm_buffers.recv_info(rank).buffer_size > 0)
    {
      assert(ghost_comm_buffers.send_info(rank).buffer_size == ghost_comm_buffers.recv_info(rank).buffer_size);
      ldbg << "UpdateGhosts: loopback buffer size=" << ghost_comm_buffers.send_info(rank).buffer_size << std::endl;
      if (!wait_pack_end)
      {
        parallel_execution_queue().wait(ghost_comm_buffers.pack_functor_lane[rank]);
      }
      ghost_cells_self = ghost_comm_buffers.process_received_buffer(parallel_execution_queue, parallel_execution_context, rank, gpu_buffer_pack);
    }

    const size_t ghost_cells_recv = ghost_comm_buffers.wait_mpi_messages(parallel_execution_queue, parallel_execution_context, rank, wait_all, gpu_buffer_pack);
    s_timers.tick(3);

    if (batch_partners)
    {
      // all messages have been received, unpack them all (including loopback) at once
      ghost_comm_buffers.start_unpack_batch(parallel_execution_queue, parallel_execution_context, gpu_buffer_pack);
      parallel_execution_queue().wait();
    }
    else
    {
      for (int p = 0; p < nprocs; p++)
      {
        parallel_execution_queue().wait(ghost_comm_buffers.unpack_functor_lane[p]);
      }
    }

    s_timers.tick(4);
    s_timers.end(rank, sizeof_ParticleTuple, ghost_comm_buffers.sendbuf_total_size(), ghost_comm_buffers.recvbuf_total_size(), std::remove_reference_t<decltype(ghost_comm_buffers)>::PackGhostFunctor::UpdateDirectionToGhost);

    if (create_cell_particles)
    {
      gridp->rebuild_particle_offsets();
    }

    ldbg << "--- end update_ghosts : received " << ghost_cells_recv << " cells and loopbacked " << ghost_cells_self << " cells" << std::endl;
  }

} // namespace exanb
