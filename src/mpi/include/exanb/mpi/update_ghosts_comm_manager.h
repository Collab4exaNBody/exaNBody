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

#include <algorithm>
#include <utility>

#include <onika/cuda/cuda.h>
#include <onika/soatl/field_tuple.h>
#include <onika/memory/allocator.h>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <onika/parallel/block_parallel_for.h>
#include <exanb/mpi/ghosts_comm_scheme.h>
#include <exanb/core/grid_particle_field_accessor.h>
#include <exanb/core/grid_fields.h>
#include <onika/yaml/yaml_enum.h>
#include <onika/soatl/field_id_tuple_utils.h>
#include <exanb/grid_cell_particles/grid_cell_values.h>


namespace exanb
{
  namespace UpdateGhostsUtils
  {
    template<typename FieldSetT> struct FieldSetToParticleTuple;
    template<typename... field_ids> struct FieldSetToParticleTuple< FieldSet<field_ids...> > { using type = onika::soatl::FieldTuple<field_ids...>; };
    template<typename FieldSetT> using field_set_to_particle_tuple_t = typename FieldSetToParticleTuple<FieldSetT>::type;

    struct GhostCellParticlesUpdateData
    {
      uint64_t m_cell_i;
      alignas(onika::memory::MINIMUM_CUDA_ALIGNMENT) uint8_t m_particles[0];

      ONIKA_HOST_DEVICE_FUNC
      inline void * particle_data(size_t sizeof_ParticleTuple, size_t idx)
      {
        return (void*) ( m_particles + ( sizeof_ParticleTuple * idx ) );
      }

      ONIKA_HOST_DEVICE_FUNC
      inline const void * particle_data(size_t sizeof_ParticleTuple, size_t idx) const
      {
        return (const void*) ( m_particles + ( sizeof_ParticleTuple * idx ) );
      }
    };

    /*
    Host side staging buffer for MPI messages. When packing/unpacking runs on a GPU, the buffer is page-locked
    (ONIKA_CU_MALLOC_HOST) : device <-> host copies to/from pageable memory are executed synchronously inside
    the memcpy call, one partner after the other, while copies to/from page-locked memory are really asynchronous
    and overlap across execution lanes.
    */
    struct UpdateGhostStagingBuffer
    {
      uint8_t * m_ptr = nullptr;
      size_t m_size = 0;
      bool m_page_locked = false;

      UpdateGhostStagingBuffer() = default;
      UpdateGhostStagingBuffer(const UpdateGhostStagingBuffer&) = delete;
      UpdateGhostStagingBuffer& operator = (const UpdateGhostStagingBuffer&) = delete;
      inline ~UpdateGhostStagingBuffer() { clear(); }

      inline uint8_t* data() { return m_ptr; }
      inline size_t size() const { return m_size; }
      inline bool empty() const { return m_size == 0; }

      inline void clear()
      {
        if( m_ptr != nullptr )
        {
          if( m_page_locked ) { ONIKA_CU_CHECK_ERRORS( ONIKA_CU_FREE_HOST( m_ptr ) ); }
          else { std::free( m_ptr ); }
        }
        m_ptr = nullptr;
        m_size = 0;
        m_page_locked = false;
      }

      inline void resize(size_t sz, bool page_locked)
      {
        if( sz == m_size && page_locked == m_page_locked ) return;
        clear();
        if( sz > 0 )
        {
          if( page_locked ) { ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_HOST( & m_ptr , sz ) ); }
          else { m_ptr = (uint8_t*) std::malloc( sz ); }
          if( m_ptr == nullptr ) { fatal_error() << "cannot allocate ghost update staging buffer ("<<sz<<" bytes)"<<std::endl; }
          std::memset( m_ptr , 0 , sz );
          m_size = sz;
          m_page_locked = page_locked;
        }
      }
    };

    struct UpdateGhostMpiBuffer
    {
      static constexpr size_t MPI_BUFFER_ALIGN = 4096;
      static_assert( MPI_BUFFER_ALIGN >= onika::memory::GenericHostAllocator::DefaultAlignBytes );
      static constexpr size_t MPI_BUFFER_ALIGN_PAD = MPI_BUFFER_ALIGN - 1;
      static constexpr size_t MPI_BUFFER_ALIGN_MASK = ~ MPI_BUFFER_ALIGN_PAD;

      onika::cuda::CudaDeviceStorage<uint8_t> m_device_buffer;
      UpdateGhostStagingBuffer m_host_buffer;
      onika::cuda::CudaDevice * m_cuda_device = nullptr;

      static inline constexpr std::ptrdiff_t aligned_ptr_diff(std::ptrdiff_t p)
      {
        return ( p + MPI_BUFFER_ALIGN_PAD ) & MPI_BUFFER_ALIGN_MASK;
      }

      static inline constexpr uint8_t* aligned_ptr_base(uint8_t* ptr)
      {
        constexpr uint8_t* zero_ptr = nullptr;
        return zero_ptr + aligned_ptr_diff( ptr - zero_ptr );
      }

      inline uint8_t* data()
      {
        return aligned_ptr_base( ( m_cuda_device != nullptr ) ? m_device_buffer.get() : m_host_buffer.data() );
      }

      inline uint8_t* mpi_buffer()
      {
        return aligned_ptr_base( m_host_buffer.empty() ? m_device_buffer.get() : m_host_buffer.data() );
      }

      inline size_t size() const // payload size
      {
        size_t sz = 0;
        if( m_device_buffer.m_shared != nullptr ) sz = m_device_buffer.m_shared->m_array_size;
        else sz = m_host_buffer.size();
        assert( m_host_buffer.empty() || m_host_buffer.size() == sz );
        if( sz > 0 )
        {
          assert( sz > MPI_BUFFER_ALIGN );
          sz -= MPI_BUFFER_ALIGN;
        }
        return sz;
      }

      inline void clear() // actually releases resources
      {
        m_device_buffer.reset();
        m_host_buffer.clear();
      }

      inline void resize(size_t req_sz, bool mpi_staging = false )
      {
        if( req_sz > 0 )
        {
          const size_t alloc_size = req_sz + MPI_BUFFER_ALIGN;
          if( m_cuda_device != nullptr )
          {
            if( m_device_buffer.get() == nullptr || alloc_size != m_device_buffer.m_shared->m_array_size )
            {
              m_device_buffer = onika::cuda::CudaDeviceStorage<uint8_t>::New( *m_cuda_device , alloc_size );
            }
          }
          if( m_cuda_device == nullptr || mpi_staging )
          {
            m_host_buffer.resize( alloc_size , m_cuda_device != nullptr );
          }
          else
          {
            m_host_buffer.clear();
          }
        }
        else
        {
          clear();
        }
      }
    };

    /*
    Single launch (batch) execution of the pack or unpack functors of all partners.
    Instead of one parallel operation per partner (one kernel launch, one device <-> host copy and one stream
    synchronization each), a single parallel operation processes a list of (partner,cell) entries and calls the
    functor of the corresponding partner for each of them. Message buffers of all partners are contiguous, thus
    a single device <-> host copy is needed.
    Entries may be grouped : entries of the same group are processed one after the other by the same GPU block
    (or CPU thread). This is used when unpacking updates from ghosts, where several partners (or several periodic
    images) may contribute to the same particles of the same cell and the merge must not execute concurrently.
    */
    struct GhostBatchEntry
    {
      uint32_t m_partner = 0;
      uint32_t m_cell = 0;
    };

    struct GhostBatchCopy
    {
      uint8_t * m_dst = nullptr;
      const uint8_t * m_src = nullptr;
      size_t m_size = 0;
    };

    template<class FuncT>
    struct GhostPartnerBatchFunctor
    {
      // device side data
      const FuncT * m_functors = nullptr;              // one functor per partner
      const GhostBatchEntry * m_entries = nullptr;     // (partner,cell) work list
      const uint32_t * m_group_start = nullptr;        // optional, start of each entry group (number of groups + 1 elements)

      // host side data, describes copies to schedule before (prolog) or after (epilog) execution
      GhostBatchCopy m_table_upload = {};              // functors and entries tables, when executing on a GPU
      GhostBatchCopy m_staging_copy[2] = {};           // message buffer <-> MPI staging buffer
      bool m_staging_copy_before = false;              // true for unpack (staging -> buffer), false for pack

      inline void operator () ( onika::parallel::block_parallel_for_gpu_prolog_t , onika::parallel::ParallelExecutionStream* stream ) const
      {
        if( m_table_upload.m_size > 0 )
        {
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MEMCPY( m_table_upload.m_dst , m_table_upload.m_src , m_table_upload.m_size , stream->m_cu_stream ) );
        }
        if( m_staging_copy_before )
        {
          for(const auto & c : m_staging_copy) if( c.m_size > 0 )
          {
            ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MEMCPY( c.m_dst , c.m_src , c.m_size , stream->m_cu_stream ) );
          }
        }
      }

      inline void operator () ( onika::parallel::block_parallel_for_cpu_prolog_t ) const
      {
        if( m_staging_copy_before )
        {
          for(const auto & c : m_staging_copy) if( c.m_size > 0 ) { std::memcpy( c.m_dst , c.m_src , c.m_size ); }
        }
      }

      inline void operator () ( onika::parallel::block_parallel_for_gpu_epilog_t , onika::parallel::ParallelExecutionStream* stream ) const
      {
        if( ! m_staging_copy_before )
        {
          for(const auto & c : m_staging_copy) if( c.m_size > 0 )
          {
            ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MEMCPY( c.m_dst , c.m_src , c.m_size , stream->m_cu_stream ) );
          }
        }
      }

      inline void operator () ( onika::parallel::block_parallel_for_cpu_epilog_t ) const
      {
        if( ! m_staging_copy_before )
        {
          for(const auto & c : m_staging_copy) if( c.m_size > 0 ) { std::memcpy( c.m_dst , c.m_src , c.m_size ); }
        }
      }

      ONIKA_HOST_DEVICE_FUNC
      inline void operator () ( uint64_t i ) const
      {
        if( m_group_start == nullptr )
        {
          const GhostBatchEntry e = m_entries[i];
          m_functors[e.m_partner]( uint64_t(e.m_cell) );
        }
        else
        {
          const uint32_t gstart = m_group_start[i];
          const uint32_t gend = m_group_start[i+1];
          for(uint32_t k=gstart;k<gend;k++)
          {
            // all threads of the block must be done with the previous entry before the next one starts
            if( k > gstart ) { ONIKA_CU_BLOCK_SYNC(); }
            const GhostBatchEntry e = m_entries[k];
            m_functors[e.m_partner]( uint64_t(e.m_cell) );
          }
        }
      }
    };

    // host side storage of the tables used by GhostPartnerBatchFunctor, and their device side copy
    template<class FuncT>
    struct GhostPartnerBatchTables
    {
      static constexpr size_t TABLE_ALIGN = 64;
      static_assert( ( TABLE_ALIGN % alignof(FuncT) ) == 0 );
      static inline constexpr size_t aligned_size(size_t n) { return ( n + TABLE_ALIGN - 1 ) & ~ ( TABLE_ALIGN - 1 ); }

      std::vector<GhostBatchEntry> m_entries;
      std::vector<uint32_t> m_group_start;  // empty if entries are not grouped
      std::vector<uint8_t> m_image;         // device table content, as it should be
      std::vector<uint8_t> m_uploaded;      // device table content, as last uploaded
      onika::cuda::CudaDeviceStorage<uint8_t> m_device_table;
      size_t m_device_table_size = 0;

      inline size_t number_of_items() const { return m_group_start.empty() ? m_entries.size() : ( m_group_start.size() - 1 ); }

      inline void clear()
      {
        m_entries.clear();
        m_group_start.clear();
        m_image.clear();
        m_uploaded.clear();
        m_device_table.reset();
        m_device_table_size = 0;
      }

      // points functor to the tables. device side copy is refreshed only if content has changed
      inline void bind( GhostPartnerBatchFunctor<FuncT>& func , const std::vector<FuncT>& functors , onika::cuda::CudaDevice * device )
      {
        func.m_table_upload = GhostBatchCopy{};
        if( device == nullptr )
        {
          func.m_functors = functors.data();
          func.m_entries = m_entries.data();
          func.m_group_start = m_group_start.empty() ? nullptr : m_group_start.data();
          return;
        }
        const size_t functors_bytes = aligned_size( functors.size() * sizeof(FuncT) );
        const size_t entries_bytes = aligned_size( m_entries.size() * sizeof(GhostBatchEntry) );
        const size_t groups_bytes = aligned_size( m_group_start.size() * sizeof(uint32_t) );
        const size_t total_bytes = functors_bytes + entries_bytes + groups_bytes;
        if( m_image.size() != total_bytes ) { m_image.assign( total_bytes , 0 ); }
        if( ! functors.empty() ) std::memcpy( m_image.data() , (const void*) functors.data() , functors.size() * sizeof(FuncT) );
        if( ! m_entries.empty() ) std::memcpy( m_image.data() + functors_bytes , m_entries.data() , m_entries.size() * sizeof(GhostBatchEntry) );
        if( ! m_group_start.empty() ) std::memcpy( m_image.data() + functors_bytes + entries_bytes , m_group_start.data() , m_group_start.size() * sizeof(uint32_t) );
        if( total_bytes > m_device_table_size )
        {
          m_device_table = onika::cuda::CudaDeviceStorage<uint8_t>::New( *device , total_bytes );
          m_device_table_size = total_bytes;
          m_uploaded.clear();
        }
        uint8_t * const dev = m_device_table.get();
        if( total_bytes > 0 && m_image != m_uploaded )
        {
          m_uploaded = m_image;
          func.m_table_upload = GhostBatchCopy{ dev , m_uploaded.data() , total_bytes };
        }
        func.m_functors = (const FuncT*) dev;
        func.m_entries = (const GhostBatchEntry*) ( dev + functors_bytes );
        func.m_group_start = m_group_start.empty() ? nullptr : (const uint32_t*) ( dev + functors_bytes + entries_bytes );
      }
    };

    struct UpdateGhostPartnerCommInfo
    {
      size_t buffer_offset = 0;
      size_t buffer_size = 0;
      int request_idx = -1;
    };



    struct UpdateGhostsCommManagerBase
    {
      virtual inline ~UpdateGhostsCommManagerBase() {}
    };
    
    template<class OptScalField=int, class OptVecField=int, class OptMatField=int>
    struct UpdateGhostsScratchWithOptionalFields
    {
      onika::memory::CudaMMVector<OptScalField> m_opt_real_fields;
      onika::memory::CudaMMVector<OptVecField> m_opt_vec3_fields;
      onika::memory::CudaMMVector<OptMatField> m_opt_mat3_fields;
      std::shared_ptr<UpdateGhostsCommManagerBase> m_comm_resources = nullptr;
    };
    using UpdateGhostsScratch = UpdateGhostsScratchWithOptionalFields<>;

    template<class PackGhostFunctorT, class UnpackGhostFunctorT>
    struct UpdateGhostsCommManager final : public UpdateGhostsCommManagerBase
    {
      using PackGhostFunctor = PackGhostFunctorT;
      using UnpackGhostFunctor = UnpackGhostFunctorT;
      using GridCellValueType = typename GridCellValues::GridCellValueType;

      int64_t m_comm_scheme_uid = -1;
      size_t m_cell_scalar_components = 0;   // buffer sizes depend on these too, not only on the scheme
      size_t m_particle_tuple_size = 0;

      UpdateGhostMpiBuffer send_buffer;
      UpdateGhostMpiBuffer recv_buffer;

      std::vector<UpdateGhostPartnerCommInfo> partner_comm_info;
      std::vector<PackGhostFunctor> pack_functors;
      std::vector<UnpackGhostFunctor> unpack_functors;
      std::vector< MPI_Request > requests;
      std::vector<int> request_to_partner_idx;
      std::vector<int> pack_functor_lane;
      std::vector<int> unpack_functor_lane;
      std::vector<bool> message_sent;

      // single launch (batch) execution of all partners' pack and unpack functors
      bool m_batch_partners = false;
      GhostPartnerBatchTables<PackGhostFunctor> m_pack_batch_tables;
      GhostPartnerBatchTables<UnpackGhostFunctor> m_unpack_batch_tables;
      GhostPartnerBatchFunctor<PackGhostFunctor> m_pack_batch_functor;
      GhostPartnerBatchFunctor<UnpackGhostFunctor> m_unpack_batch_functor;

      int active_requests = 0;
      int total_requests = 0;
      int m_num_procs = 0;

      inline int64_t comm_scheme_uid() const { return m_comm_scheme_uid; }

      inline int num_procs() const { return m_num_procs; }

      inline void initialize_number_of_partners(int np)
      {
        // first nprocs elements are reserved for receives from partners
        // last nprocs elements are reserved for sends to partners
        m_num_procs = np;
        partner_comm_info.assign( 2 * np , UpdateGhostPartnerCommInfo{} );
        pack_functors.assign( np , PackGhostFunctor{} );
        unpack_functors.assign( np , UnpackGhostFunctor{} );
        message_sent.assign( np , false );
        pack_functor_lane.assign( np , onika::parallel::UNDEFINED_EXECUTION_LANE );
        unpack_functor_lane.assign( np , onika::parallel::UNDEFINED_EXECUTION_LANE );
      }

      inline UpdateGhostPartnerCommInfo& recv_info(int p) { return partner_comm_info[p]; }
      inline const UpdateGhostPartnerCommInfo& recv_info(int p) const { return partner_comm_info[p]; }
      inline UpdateGhostPartnerCommInfo& send_info(int p) { return partner_comm_info[num_procs()+p]; }
      inline const UpdateGhostPartnerCommInfo& send_info(int p) const { return partner_comm_info[num_procs()+p]; }

      inline void update_from_comm_scheme(
          int rank
        , const GhostCommunicationScheme& comm_scheme
        , auto & ghost_comm_buffers
        , const auto & cells_accessor
        , GridCellValueType * cell_scalars
        , size_t cell_scalar_components
        , const auto & update_fields
        , const GhostBoundaryModifier& ghost_boundary
        , onika::cuda::CudaDevice * alloc_on_device
        , bool staging_buffer
        , bool concurrent_buffer_pack
        , bool batch_partners = false
        , bool batch_on_device = true )
      {
        constexpr size_t sizeof_CellParticlesUpdateData = sizeof(GhostCellParticlesUpdateData);
        const size_t sizeof_ParticleTuple = onika::soatl::field_id_tuple_size_bytes( update_fields );
        constexpr size_t sizeof_GridCellValueType = sizeof(GridCellValueType);

        bool rebuild_functors = false;

        if( alloc_on_device != send_buffer.m_cuda_device )
        {
          send_buffer.clear();
          send_buffer.m_cuda_device = alloc_on_device;
          rebuild_functors = true;
        }

        if( alloc_on_device != recv_buffer.m_cuda_device )
        {
          recv_buffer.clear();
          recv_buffer.m_cuda_device = alloc_on_device;
          rebuild_functors = true;
        }

        const int nprocs = comm_scheme.m_partner.size();

        // buffer sizes depend on the scheme, but also on the number of cell value components (fields can be
        // added to grid_cell_values between two calls with the same scheme) and on the updated particle fields
        if( comm_scheme.uid() > comm_scheme_uid() || cell_scalar_components != m_cell_scalar_components || sizeof_ParticleTuple != m_particle_tuple_size )
        {
          m_cell_scalar_components = cell_scalar_components;
          m_particle_tuple_size = sizeof_ParticleTuple;
          initialize_number_of_partners( nprocs );
          assert( nprocs == num_procs() );
          size_t recv_buffer_offset = 0;
          size_t send_buffer_offset = 0;
          for(int p=0;p<nprocs;p++)
          {
            const size_t cells_to_receive = comm_scheme.m_partner[p].m_receives.size();
            const size_t particles_to_receive = comm_scheme.m_partner[p].m_particles_to_receive;
  #         ifndef NDEBUG
            size_t particles_to_receive_chk = 0;
            for(size_t i=0;i<cells_to_receive;i++)
            {
              particles_to_receive_chk += ghost_cell_receive_info(comm_scheme.m_partner[p].m_receives[i]).m_n_particles;
            }
            assert( particles_to_receive == particles_to_receive_chk );
  #         endif
            std::ptrdiff_t recv_buffer_size = ( cells_to_receive * ( sizeof_CellParticlesUpdateData + sizeof_GridCellValueType * cell_scalar_components ) ) + ( particles_to_receive * sizeof_ParticleTuple );
            recv_buffer_size = UpdateGhostMpiBuffer::aligned_ptr_diff(recv_buffer_size);

            const size_t cells_to_send = comm_scheme.m_partner[p].m_sends.size();
            const size_t particles_to_send = comm_scheme.m_partner[p].m_particles_to_send;
  #         ifndef NDEBUG
            size_t particles_to_send_chk = 0;
            for(size_t i=0;i<cells_to_send;i++)
            {
              particles_to_send_chk += comm_scheme.m_partner[p].m_sends[i].m_particle_i.size();
            }
            assert( particles_to_send == particles_to_send_chk );
  #         endif
            std::ptrdiff_t send_buffer_size = ( cells_to_send * ( sizeof_CellParticlesUpdateData + sizeof_GridCellValueType * cell_scalar_components ) ) + ( particles_to_send * sizeof_ParticleTuple );
            send_buffer_size = UpdateGhostMpiBuffer::aligned_ptr_diff( send_buffer_size );

            recv_info(p).buffer_offset = recv_buffer_offset;
            recv_info(p).buffer_size = recv_buffer_size;
            recv_buffer_offset += recv_buffer_size;

            send_info(p).buffer_offset = send_buffer_offset;
            send_info(p).buffer_size = send_buffer_size;
            send_buffer_offset += send_buffer_size;
          }

          initialize_requests( rank );

          m_comm_scheme_uid = comm_scheme.generate_uid();
          rebuild_functors = true;
          // lout << "scheme UID "<<comm_scheme.uid()<<" -> updated resource UID "<< m_comm_scheme_uid<<std::endl;
        }
        /* else
        {
          lout << "scheme UID "<<comm_scheme.uid()<<" -> cached resource UID "<< m_comm_scheme_uid<<std::endl;
        } */

        // (re)allocate main packing/unpacking buffers if needed
        if( recvbuf_total_size() > recv_buffer.size() ) { rebuild_functors=true; recv_buffer.resize( recvbuf_total_size() , staging_buffer ); }
        if( sendbuf_total_size() > send_buffer.size() ) { rebuild_functors=true; send_buffer.resize( sendbuf_total_size() , staging_buffer ); }

        if( rebuild_functors )
        {
          int next_lane = 0;
          for(int p=0;p<nprocs;p++)
          {
            pack_functors[p].initialize( rank, p, comm_scheme, ghost_comm_buffers, cells_accessor, cell_scalars, cell_scalar_components, update_fields, ghost_boundary, staging_buffer );
            if( pack_functors[p].ready_for_execution() )
            {
              pack_functor_lane[p] = concurrent_buffer_pack ? ( next_lane++ ) : onika::parallel::DEFAULT_EXECUTION_LANE ;
            }
            unpack_functors[p].initialize( rank, p, comm_scheme, ghost_comm_buffers, cells_accessor, cell_scalars, cell_scalar_components, update_fields, ghost_boundary, staging_buffer );
            if( unpack_functors[p].ready_for_execution() )
            {
              unpack_functor_lane[p] = (p==rank) ? pack_functor_lane[p] : ( concurrent_buffer_pack ? ( next_lane++ ) : onika::parallel::DEFAULT_EXECUTION_LANE );
            }
          }
        }
        else
        {
          for(int p=0;p<nprocs;p++)
          {
            pack_functors[p].update_parameters( rank, p, comm_scheme, ghost_comm_buffers, cells_accessor, cell_scalars, cell_scalar_components, update_fields, ghost_boundary, staging_buffer );
            unpack_functors[p].update_parameters( rank, p, comm_scheme, ghost_comm_buffers, cells_accessor, cell_scalars, cell_scalar_components, update_fields, ghost_boundary, staging_buffer );
          }
        }

        if( batch_partners )
        {
          if( rebuild_functors || ! m_batch_partners ) { build_batch_entries( rank , comm_scheme ); }
          m_batch_partners = true;
          onika::cuda::CudaDevice * const table_device = batch_on_device ? alloc_on_device : nullptr;
          m_pack_batch_tables.bind( m_pack_batch_functor , pack_functors , table_device );
          m_unpack_batch_tables.bind( m_unpack_batch_functor , unpack_functors , table_device );
          set_batch_staging_copies( rank );
        }
        else if( m_batch_partners )
        {
          m_batch_partners = false;
          m_pack_batch_tables.clear();
          m_unpack_batch_tables.clear();
        }
      }

      inline bool batch_partners() const { return m_batch_partners; }

      // build work lists for single launch execution of all partners' functors
      inline void build_batch_entries( int rank , const GhostCommunicationScheme& comm_scheme )
      {
        static constexpr bool FWD = PackGhostFunctor::UpdateDirectionToGhost;
        const int nprocs = num_procs();

        auto & pack_entries = m_pack_batch_tables.m_entries;
        pack_entries.clear();
        m_pack_batch_tables.m_group_start.clear();
        for(int p=0;p<nprocs;p++)
        {
          if( pack_functors[p].ready_for_execution() )
          {
            const size_t n = pack_functors[p].cell_count();
            for(size_t i=0;i<n;i++) pack_entries.push_back( GhostBatchEntry{ uint32_t(p) , uint32_t(i) } );
          }
        }

        auto & unpack_entries = m_unpack_batch_tables.m_entries;
        auto & unpack_groups = m_unpack_batch_tables.m_group_start;
        unpack_entries.clear();
        unpack_groups.clear();
        for(int p=0;p<nprocs;p++)
        {
          if( unpack_functors[p].ready_for_execution() )
          {
            const size_t n = unpack_functors[p].cell_count();
            for(size_t i=0;i<n;i++) unpack_entries.push_back( GhostBatchEntry{ uint32_t(p) , uint32_t(i) } );
          }
        }

        if( ! FWD )
        {
          // updates from ghosts are merged into owned cells, and a cell may receive contributions from
          // several partners (or several times from the same one). entries are sorted and grouped by destination cell
          // so that contributions to a cell are merged one after the other, always in the same order.
          auto dest_cell = [&comm_scheme]( const GhostBatchEntry& e ) -> size_t { return comm_scheme.m_partner[e.m_partner].m_sends[e.m_cell].m_cell_i; };
          std::vector< std::pair<size_t,GhostBatchEntry> > keyed;
          keyed.reserve( unpack_entries.size() );
          for(const auto & e : unpack_entries) keyed.push_back( { dest_cell(e) , e } );
          std::stable_sort( keyed.begin() , keyed.end() , []( const auto & a , const auto & b ) -> bool { return a.first < b.first; } );
          const size_t n = keyed.size();
          for(size_t k=0;k<n;k++)
          {
            unpack_entries[k] = keyed[k].second;
            if( k == 0 || keyed[k].first != keyed[k-1].first ) unpack_groups.push_back( k );
          }
          unpack_groups.push_back( n );
        }
      }

      // a single copy between device side message buffer and MPI staging buffer, skipping loopback data if possible
      inline void set_batch_staging_copies( int rank )
      {
        static constexpr bool FWD = PackGhostFunctor::UpdateDirectionToGhost;
        auto set_copies = [rank,this]( UpdateGhostMpiBuffer& buf , bool is_send_buffer , bool to_staging , GhostBatchCopy * copies )
        {
          copies[0] = copies[1] = GhostBatchCopy{};
          if( buf.m_host_buffer.empty() || buf.m_cuda_device == nullptr || buf.data() == buf.mpi_buffer() ) return;
          const size_t total = is_send_buffer ? sendbuf_total_size() : recvbuf_total_size();
          size_t self_start = total , self_end = total;
          if( rank >= 0 && rank < num_procs() )
          {
            const auto & info = is_send_buffer ? send_info(rank) : recv_info(rank);
            if( info.buffer_size > 0 ) { self_start = info.buffer_offset; self_end = info.buffer_offset + info.buffer_size; }
          }
          uint8_t * const dev = buf.data();
          uint8_t * const stg = buf.mpi_buffer();
          const size_t range[2][2] = { { 0 , self_start } , { self_end , total } };
          for(int r=0;r<2;r++)
          {
            if( range[r][1] > range[r][0] )
            {
              const size_t off = range[r][0];
              const size_t sz = range[r][1] - range[r][0];
              copies[r] = to_staging ? GhostBatchCopy{ stg + off , dev + off , sz } : GhostBatchCopy{ dev + off , stg + off , sz };
            }
          }
        };
        // packed data lies in send buffer for updates to ghosts, in receive buffer for updates from ghosts
        m_pack_batch_functor.m_staging_copy_before = false;
        set_copies( FWD ? send_buffer : recv_buffer , FWD , true , m_pack_batch_functor.m_staging_copy );
        m_unpack_batch_functor.m_staging_copy_before = true;
        set_copies( FWD ? recv_buffer : send_buffer , !FWD , false , m_unpack_batch_functor.m_staging_copy );
      }

      // returns the number of mpi sends to perform on packed buffers
      inline size_t start_pack_functors( const auto & peq_func, const auto & pec_func, int rank, bool allow_gpu_exec )
      {
        const int nprocs = num_procs();
        size_t mpi_send_count = 0;
        if( m_batch_partners )
        {
          for(int p=0;p<nprocs;p++)
          {
            if( p != rank && pack_functors[p].ready_for_execution() ) ++ mpi_send_count;
          }
          const size_t n = m_pack_batch_tables.number_of_items();
          if( n > 0 )
          {
            onika::parallel::BlockParallelForOptions par_for_opts = {};
            par_for_opts.enable_gpu = allow_gpu_exec ;
            peq_func() << onika::parallel::set_lane(onika::parallel::DEFAULT_EXECUTION_LANE)
                       << onika::parallel::block_parallel_for( n, m_pack_batch_functor, pec_func("send_pack") , par_for_opts )
                       << onika::parallel::flush;
          }
          return mpi_send_count;
        }
        for(int p=0;p<nprocs;p++)
        {
          if( pack_functors[p].ready_for_execution() )
          {
            const size_t cells_to_send = pack_functors[p].cell_count();
            assert( cells_to_send > 0 );
            onika::parallel::BlockParallelForOptions par_for_opts = {};
            par_for_opts.enable_gpu = allow_gpu_exec ;
            peq_func() << onika::parallel::set_lane(pack_functor_lane[p])
                       << onika::parallel::block_parallel_for( cells_to_send, pack_functors[p], pec_func("send_pack") , par_for_opts );
            if( p != rank ) ++ mpi_send_count;
          }
        }
        peq_func() << onika::parallel::flush;
        return mpi_send_count;
      }

      // single launch unpack of all received (and loopback) buffers. all messages must have been received
      inline void start_unpack_batch( const auto & peq_func, const auto & pec_func, bool allow_gpu_exec )
      {
        assert( m_batch_partners );
        const size_t n = m_unpack_batch_tables.number_of_items();
        if( n > 0 )
        {
          onika::parallel::BlockParallelForOptions par_for_opts = {};
          par_for_opts.enable_gpu = allow_gpu_exec ;
          peq_func() << onika::parallel::set_lane(onika::parallel::DEFAULT_EXECUTION_LANE)
                     << onika::parallel::block_parallel_for( n, m_unpack_batch_functor, pec_func("recv_unpack") , par_for_opts )
                     << onika::parallel::flush;
        }
      }

      inline void start_unpack_functor( const auto & peq_func, const auto & pec_func, int p, bool allow_gpu_exec )
      {
        if( m_batch_partners ) return; // unpacked later on, all partners at once, see start_unpack_batch
        if( unpack_functors[p].ready_for_execution() )
        {
          const size_t cells_to_recv = unpack_functors[p].cell_count();
          assert( cells_to_recv > 0 );
          onika::parallel::BlockParallelForOptions par_for_opts = {};
          par_for_opts.enable_gpu = allow_gpu_exec ;
          peq_func() << onika::parallel::set_lane(unpack_functor_lane[p])
                     << onika::parallel::block_parallel_for( cells_to_recv, unpack_functors[p], pec_func("recv_unpack") , par_for_opts )
                     << onika::parallel::flush;
        }
      }

      inline int start_mpi_receives(MPI_Comm comm, int comm_tag, int rank)
      {
        static constexpr bool FWD = PackGhostFunctor::UpdateDirectionToGhost;
        static_assert( FWD == UnpackGhostFunctor::UpdateDirectionToGhost );
        const int nprocs = num_procs();
        const int partner_idx_start = FWD ? 0 : nprocs;
        [[maybe_unused]] const size_t buf_total_size = FWD ? recvbuf_total_size() : sendbuf_total_size();
        int active_recvs = 0;
        for(int p=0;p<nprocs;p++)
        {
          const int partner_idx = partner_idx_start + p;
          auto & partner_info = partner_comm_info[partner_idx];
          if( p!=rank && unpack_functors[p].ready_for_execution() )
          {
            assert( unpack_functors[p].buffer_size() > 0 );
            assert( unpack_functors[p].buffer_size() == partner_info.buffer_size );
            assert( partner_info.request_idx != -1 );
            assert( request_to_partner_idx[partner_info.request_idx] == partner_idx );
            assert( partner_info.buffer_offset + partner_info.buffer_size <= buf_total_size );
            assert( partner_rank_from_request_index(partner_info.request_idx) == p );
            MPI_Irecv( (char*) unpack_functors[p].mpi_buffer(), partner_info.buffer_size, MPI_CHAR, p, comm_tag, comm, request_ptr(partner_info.request_idx) );
            ++ active_recvs;
          }
        }
        return active_recvs;
      }

      inline void resize_received_cells(auto * const cells, const auto & cell_allocator, auto create_particles )
      {
        if constexpr ( create_particles )
        {
          const int nprocs = num_procs();
          for(int p=0;p<nprocs;p++)
          {
            unpack_functors[p].resize_received_cells(cells,cell_allocator);
          }
        }
      }

      inline size_t process_received_buffer(const auto & peq_func, const auto & pec_func, int p, bool allow_gpu_exec )
      {
        start_unpack_functor( peq_func, pec_func, p, allow_gpu_exec );
        return unpack_functors[p].cell_count();
      };

      inline int start_ready_mpi_sends(const auto & peq_func, MPI_Comm comm, int comm_tag, int rank, bool serialized_pack)
      {
        static constexpr bool FWD = PackGhostFunctor::UpdateDirectionToGhost;
        static_assert( FWD == UnpackGhostFunctor::UpdateDirectionToGhost );
        const int nprocs = num_procs();
        const int partner_idx_start = FWD ? nprocs : 0;
        [[maybe_unused]] const size_t buf_total_size = FWD ? sendbuf_total_size() : recvbuf_total_size();
        int started_sends = 0;
        for(int p=0;p<nprocs;p++)
        {
          const int partner_idx = partner_idx_start + p;
          auto & partner_info = partner_comm_info[partner_idx];
          if( p!=rank && !message_sent[p] && partner_info.buffer_size > 0 )
          {
            assert( pack_functors[p].buffer_size() == partner_info.buffer_size );
            assert( partner_rank_from_request_index(partner_info.request_idx) == p );
            assert( request_to_partner_idx[partner_info.request_idx] == partner_idx );
            assert( partner_info.buffer_offset + partner_info.buffer_size <= buf_total_size );
            const bool ready = serialized_pack ? true : peq_func().query_status( pack_functor_lane[p] );
            if( ready )
            {
              MPI_Isend( (char*) pack_functors[p].mpi_buffer() , partner_info.buffer_size, MPI_CHAR, p, comm_tag, comm, request_ptr(partner_info.request_idx) );
              message_sent[p] = true;
              ++ started_sends;
            }
          }
        }
        return started_sends;
      }

      inline size_t wait_mpi_messages(const auto & peq_func, const auto & pec_func, int rank, bool wait_all, bool gpu_buffer_pack)
      {
        static constexpr bool FWD = PackGhostFunctor::UpdateDirectionToGhost;
        static_assert( FWD == UnpackGhostFunctor::UpdateDirectionToGhost );
        [[maybe_unused]] const int nprocs = num_procs();
        size_t ghost_cells_recv = 0;

        if( wait_all )
        {
          MPI_Waitall( number_of_active_requests() , requests_data() , MPI_STATUS_IGNORE );
        }

        while( number_of_active_requests() > 0 )
        {
          int reqidx = MPI_UNDEFINED;
          if( wait_all )
          {
            reqidx = number_of_active_requests() - 1;
          }
          else
          {
            if( number_of_active_requests() == 1 )
            {
              MPI_Wait(requests_data(),MPI_STATUS_IGNORE);
              reqidx = 0;
            }
            else
            {
              MPI_Waitany( number_of_active_requests() , requests_data() , &reqidx , MPI_STATUS_IGNORE );
            }
          }
          
          if( reqidx == MPI_UNDEFINED ) { fatal_error() << "Undefined request index returned by MPI_Waitany"<<std::endl; }
          
          if( reqidx<0 || reqidx >= number_of_active_requests() ) { fatal_error() << "bad request index "<<reqidx<<std::endl; }
          const int p = partner_rank_from_request_index(reqidx);
          assert( p >= 0 && p < nprocs );
          const bool is_recv = FWD ? request_index_is_recv(reqidx) : request_index_is_send(reqidx);
          if( is_recv )
          {
            assert( p != rank );
            ghost_cells_recv += process_received_buffer(peq_func, pec_func, p, gpu_buffer_pack);
          }
          deactivate_request( reqidx );
        }
        
        return ghost_cells_recv;
      }

      inline uint8_t * mpi_send_buffer()
      {
        return send_buffer.mpi_buffer();
      }

      inline uint8_t * mpi_recv_buffer()
      {
        return recv_buffer.mpi_buffer();
      }

      inline void initialize_requests( int rank )
      {
        const int nprocs = num_procs(); //comm_scheme.m_partner.size();

        requests.assign( 2 * nprocs , MPI_REQUEST_NULL );
        request_to_partner_idx.assign( 2 * nprocs , -1 );
        active_requests = 0;

        // rebuild partner index map from requests indices in request array
        for(int p=0;p<nprocs;p++)
        {
          if( p != rank && recv_info(p).buffer_size > 0 )
          {
            recv_info(p).request_idx = active_requests;
            request_to_partner_idx[active_requests] = p;
            ++ active_requests;
          }
        }
        for(int p=0;p<nprocs;p++)
        {
          if( p != rank && send_info(p).buffer_size > 0 )
          {
            send_info(p).request_idx = active_requests;
            request_to_partner_idx[active_requests] = nprocs + p;
            ++ active_requests;
          }
        }
        total_requests = active_requests;
      }

      inline void free_requests()
      {
        for(auto & req : requests)
        {
          if( req != MPI_REQUEST_NULL )
          {
            MPI_Request_free( & req );
          }
        }
        requests.clear();
      }

      inline void reactivate_requests()
      {
        active_requests = total_requests;
        message_sent.assign( num_procs() , false );
      }

      inline uint8_t* sendbuf_ptr(int p) { return send_buffer.data() + send_info(p).buffer_offset; }
      inline size_t sendbuf_total_size() const { return send_info(num_procs()-1).buffer_offset + send_info(num_procs()-1).buffer_size; }

      inline uint8_t* recvbuf_ptr(int p) { return recv_buffer.data() + recv_info(p).buffer_offset; }
      inline size_t recvbuf_total_size() const { return recv_info(num_procs()-1).buffer_offset + recv_info(num_procs()-1).buffer_size; }

      inline int number_of_requests() const { return total_requests; }
      inline int number_of_active_requests() const { return active_requests; }
      inline MPI_Request* requests_data() { return requests.data(); }
      inline MPI_Request* request_ptr(int req_idx) { return & requests[req_idx]; }
      inline int partner_rank_from_request_index(int req_idx) const
      {
        const int p = request_to_partner_idx[req_idx];
        const int np = num_procs();
        return (p < np) ? p : (p - np);
      }
      inline bool request_index_is_recv(int req_idx) const
      {
        const int np = num_procs();
        return request_to_partner_idx[req_idx] < np;
      }
      inline bool request_index_is_send(int req_idx) const { return ! request_index_is_recv(req_idx); }

      // swap request to end of active requests and decreases active request count
      inline void deactivate_request(int req_idx)
      {
        assert( req_idx < active_requests && active_requests > 0 );
        if( req_idx != (active_requests-1) )
        {
          std::swap( requests[req_idx] , requests[active_requests-1] );
          std::swap( request_to_partner_idx[req_idx] , request_to_partner_idx[active_requests-1] );
          partner_comm_info[request_to_partner_idx[req_idx          ]].request_idx = req_idx;
          partner_comm_info[request_to_partner_idx[active_requests-1]].request_idx = active_requests-1;
        }
        -- active_requests;
      }

      inline ~UpdateGhostsCommManager() override
      {
        // lout <<"free comm resources UID = "<<m_comm_scheme_uid<<std::endl;
        free_requests();
      }

    };

  } // template utilities used only inside UpdateGhostsNode

}

namespace onika
{
  namespace parallel
  {
    template<class FuncT>
    struct BlockParallelForFunctorTraits< exanb::UpdateGhostsUtils::GhostPartnerBatchFunctor<FuncT> >
    {
      static inline constexpr bool CudaCompatible = BlockParallelForFunctorTraits<FuncT>::CudaCompatible;
    };
  }
}
