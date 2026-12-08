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

#include <onika/log.h>
#include <onika/scg/operator.h>
#include <onika/scg/operator_factory.h>
#include <onika/scg/operator_slot.h>
#include <onika/math/basic_types.h>
#include <onika/physics/units.h>

#include <exanb/core/config.h> // for MAX_PARTICLE_NEIGHBORS constant
#include <exanb/core/grid.h>
#include <exanb/core/domain.h>
#include <exanb/compute/compute_cell_particle_pairs.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/particle_neighbors/chunk_neighbors.h> // for MAX_PARTICLE_NEIGHBORS constant
#include <exanb/particle_neighbors/chunk_neighbors_ell.h>
#include <exanb/core/grid_algorithm.h>
#include <exanb/core/xform.h>
#include <onika/parallel/block_parallel_for.h>
#include <onika/memory/allocator.h>
#include <onika/cuda/cuda_error.h>
#include <memory>

// this allows for parallel compilation of templated operator for each available field set
namespace md
{
  using namespace exanb;

  // LennardJones Parameters
  struct LennardJonesParms
  {
    double epsilon = 0.0;
    double sigma = 0.0;
  };

  ONIKA_HOST_DEVICE_FUNC inline void lj_compute_energy(const LennardJonesParms& p, double r, double& e, double& de)
  {
    assert( r > 0. );
    const double inv_r = 1.0 / r;
    const double ratio = p.sigma * inv_r;
    const double ratio2 = ratio * ratio;
    const double ratio6 = ratio2 * ratio2 * ratio2;   // attractive
    const double ratio12 = ratio6 * ratio6;  // repulsive
    e = 4. * p.epsilon * (ratio12-ratio6) ;
    de = ( -24. * p.epsilon * (2.*ratio12-ratio6) ) * inv_r;
  }

  // interaction potential compute functor
  template<bool SharedComputeBuffer=false>
  struct alignas(onika::memory::DEFAULT_ALIGNMENT) LennardJonesForceFunctor
  {
    // potential function parameters
    const LennardJonesParms m_params;

    // concrete type of computation buffer and particle container may vary,
    // we use templates here to adapat to various situations
    template<class ComputePairBufferT, class CellParticlesT> 
    ONIKA_HOST_DEVICE_FUNC inline void operator () (
      size_t n,                          // number of neighbor particles
      const ComputePairBufferT& buffer,  // neighbors buffer
      double& fx,                        // central particle's force/X reference
      double& fy,                        // central particle's force/Y reference
      double& fz,                        // central particle's force/Z reference
      CellParticlesT* cells              // arrays of all cells, in case we need to chase for additional particle informations
      ) const
    {
      assert( size_t(buffer.count) == n );

      // local energy and force contributions to the particle
      double tl_fx = 0.0;
      double tl_fy = 0.0;
      double tl_fz = 0.0;
      
      const size_t loop_start = SharedComputeBuffer ? ONIKA_CU_THREAD_IDX : 0;
      const size_t loop_increment = SharedComputeBuffer ? ONIKA_CU_BLOCK_SIZE : 1;

      for(size_t i=loop_start;i<n;i+=loop_increment)
      {
        const double r = std::sqrt(buffer.d2[i]);
        double pair_e=0.0, pair_de=0.0;
        lj_compute_energy( m_params, r, pair_e, pair_de );
        const auto interaction_weight = buffer.nbh_data.get(i);
        pair_de *= interaction_weight / r;        
        tl_fx += pair_de * buffer.drx[i];  // force is energy derivative multiplied by rij vector, sum force contributions for all neighbor particles
        tl_fy += pair_de * buffer.dry[i];
        tl_fz += pair_de * buffer.drz[i];
      }
      
      ONIKA_CU_ATOMIC_ADD( fx , tl_fx );
      ONIKA_CU_ATOMIC_ADD( fy , tl_fy );
      ONIKA_CU_ATOMIC_ADD( fz , tl_fz );
    }

    // ComputeBuffer less computation without virial
    template<class CellParticlesT>
    ONIKA_HOST_DEVICE_FUNC inline void operator () (
        Vec3d dr
      , double d2
      , double& fx
      , double& fy
      , double& fz
      , CellParticlesT* cells
      , size_t neighbor_cell
      , size_t neighbor_particle
      , double interaction_weight ) const
    {
      const double r = sqrt(d2);
      double pair_e = 0.0 , pair_de = 0.0;
      lj_compute_energy( m_params, r, pair_e, pair_de );
      pair_de *= interaction_weight / r;        
      fx += pair_de * dr.x;
      fy += pair_de * dr.y;
      fz += pair_de * dr.z;
    }

  };

}

namespace exanb
{

  // specialize functor traits to allow Cuda execution space
  template<bool SharedComputeBuffer>
  struct ComputePairTraits< md::LennardJonesForceFunctor<SharedComputeBuffer> >
  {
    static inline constexpr bool ComputeBufferCompatible = true;
    static inline constexpr bool BlockSharedComputeBuffer = SharedComputeBuffer;
    static inline constexpr bool BufferLessCompatible = ! SharedComputeBuffer;
    static inline constexpr bool CudaCompatible = true;
  };

}

// Yaml conversion operators, allows to read potential parameters from config file
namespace YAML
{

  template<> struct convert< md::LennardJonesParms >
  {
    static bool decode(const Node& node, md::LennardJonesParms & v)
    {
      v = md::LennardJonesParms {};
      if( !node.IsMap() ) { return false; }
      v.epsilon = node["epsilon"].as<onika::physics::Quantity>().convert();
      v.sigma   = node["sigma"]  .as<onika::physics::Quantity>().convert();
      return true;
    }
  };

}

namespace md
{
  using namespace exanb;

  template<
    class GridT,
    class = AssertGridHasFields< GridT, field::_fx ,field::_fy ,field::_fz >
    >
  class LennardJonesForce : public OperatorNode
  {
    // ========= I/O slots =======================
    ADD_SLOT( LennardJonesParms         , config          , INPUT        , REQUIRED , DocString{"Lennard-Jones potential parameters"} );
    ADD_SLOT( double                    , rcut            , INPUT        , 0.0 , DocString{"Cutoff distance"} );
    ADD_SLOT( exanb::GridChunkNeighbors , chunk_neighbors , INPUT        , exanb::GridChunkNeighbors{} , DocString{"neighbor list"} );
    ADD_SLOT( bool                      , ghost           , INPUT        , false , DocString{"Enables computation in ghost cells"});
    ADD_SLOT( bool                      , experimental_ccb, INPUT        , false , DocString{"Enables collabortaive (all threads in a block) computation of forces for a single atom"});
    ADD_SLOT( Domain                    , domain          , INPUT        , REQUIRED , DocString{"Simulation domain"});
    ADD_SLOT( double                    , rcut_max        , INPUT_OUTPUT , 0.0 , DocString{"Updated max rcut"});
    ADD_SLOT( GridT                     , grid            , INPUT_OUTPUT , DocString{"Local sub-domain particles grid"} );

    // shortcut to the Compute buffer used (and passed to functor) by compute_pair_singlemat
    using ComputeBuffer = ComputePairBuffer2<false,false>;
    static inline constexpr FieldSet< field::_fx ,field::_fy ,field::_fz > compute_field_set = {};

  public:
    // Operator execution
    inline void execute () override final
    {
      assert( chunk_neighbors->number_of_cells() == grid->number_of_cells() );

      *rcut_max = std::max( *rcut , *rcut_max );
      if( grid->number_of_cells() == 0 ) { return; }

      ComputePairOptionalLocks<false> cp_locks {};
      exanb::GridChunkNeighborsLightWeightIt<false> nbh_it{ *chunk_neighbors };
      auto force_buf = make_compute_pair_buffer<ComputeBuffer>();

      LinearXForm cp_xform { domain->xform() };
      auto optional = make_compute_pair_optional_args( nbh_it, ComputePairNullWeightIterator{} , cp_xform, cp_locks );

      if( *experimental_ccb )
      {
        LennardJonesForceFunctor<true> force_op = { *config };
        compute_cell_particle_pairs( *grid, *rcut, *ghost, optional, force_buf, force_op , compute_field_set , parallel_execution_context() );      
      }
      else
      {
        LennardJonesForceFunctor<false> force_op = { *config };
        compute_cell_particle_pairs( *grid, *rcut, *ghost, optional, force_buf, force_op , compute_field_set , parallel_execution_context() );      
      }
    }

  };

  template<class GridT> using LennardJonesForceTmpl = LennardJonesForce<GridT>;

  // =====================================================================================================
  // lennard_jones_force_ell : same physics as lennard_jones_force, GPU-oriented data layout
  //
  // lennard_jones_force decodes the compressed chunk neighbor stream at every step, in every thread,
  // and gathers x, y and z of each neighbor from 3 separate arrays. Here:
  //  - positions of all particles (ghosts included) are packed once per step into one array of
  //    32-byte {x,y,z,0} elements, indexed by the grid's particle offsets: 1 load per neighbor ;
  //  - the chunk neighbor lists are decoded only when they are rebuilt (GridChunkNeighbors::m_build_id)
  //    into a fixed-width transposed ("ELL") list: neighbor j of particle i is at nbh[j*stride+i], so
  //    the consecutive threads of a block (consecutive particles of a cell) read consecutive addresses ;
  //  - one thread per particle, no atomics, no reduction (the particle owns its force) ;
  //  - r^2 formulation: no sqrt, a single division per pair.
  // Forces are accumulated into fx,fy,fz (zero_particle_force must run before), like lennard_jones_force.
  // =====================================================================================================

  struct alignas(32) LJPackedPos { double x, y, z, w; };

  struct LJR2Params
  {
    double eps24 = 0.0;   // 24 epsilon
    double sigma2 = 0.0;  // sigma^2
    double rcut2 = 0.0;
  };

  // pack rx,ry,rz of every particle of a cell into pos[offset[cell]+p]
  template<class CellsT>
  struct LJPackPositionsFunctor
  {
    CellsT m_cells;
    const size_t * m_offset = nullptr;
    LJPackedPos * m_pos = nullptr;
    IJK m_dims = {0,0,0};
    ONIKA_HOST_DEVICE_FUNC inline void operator () ( const onikaInt3_t& c ) const
    {
      const size_t cell = grid_ijk_to_index( m_dims , IJK{ c.x , c.y , c.z } );
      const unsigned int n = m_cells[cell].size();
      const double * __restrict__ rx = m_cells[cell].field_pointer_or_null(field::rx);
      const double * __restrict__ ry = m_cells[cell].field_pointer_or_null(field::ry);
      const double * __restrict__ rz = m_cells[cell].field_pointer_or_null(field::rz);
      LJPackedPos * __restrict__ out = m_pos + m_offset[cell];
      for(unsigned int p=ONIKA_CU_THREAD_IDX; p<n; p+=ONIKA_CU_BLOCK_SIZE) out[p] = LJPackedPos{ rx[p], ry[p], rz[p], 0.0 };
    }
  };

  // ELL state, shared by every lennard_jones_force_ell of the simulation graph (slot lj_ell_cache): the
  // operator is instantiated once per place it appears in the graph (first iteration, time loop, ...), and
  // all of them must reuse the same list instead of each building its own copy
  struct LJEllState
  {
    EllBuffer<LJPackedPos> m_pos;
    EllNeighbors m_nbh;
  };
  struct LJEllCache
  {
    std::shared_ptr<LJEllState> m_state;
  };

  // one thread per particle of the cell (block = cell), loop over its ELL neighbors
  template<class CellsT, bool HasXForm>
  struct LJForceEllFunctor
  {
    CellsT m_cells;
    const size_t * m_offset = nullptr;
    const LJPackedPos * m_pos = nullptr;
    const uint32_t * m_nbh = nullptr;
    const uint32_t * m_count = nullptr;
    size_t m_stride = 0;
    IJK m_dims = {0,0,0};
    LJR2Params m_p = {};
    LinearXForm m_xform = {};

    ONIKA_HOST_DEVICE_FUNC inline void operator () ( const onikaInt3_t& c ) const
    {
      const size_t cell = grid_ijk_to_index( m_dims , IJK{ c.x , c.y , c.z } );
      const unsigned int n = m_cells[cell].size();
      double * __restrict__ fx = m_cells[cell].field_pointer_or_null(field::fx);
      double * __restrict__ fy = m_cells[cell].field_pointer_or_null(field::fy);
      double * __restrict__ fz = m_cells[cell].field_pointer_or_null(field::fz);
      const size_t base = m_offset[cell];
      const double eps24 = m_p.eps24, sigma2 = m_p.sigma2, rcut2 = m_p.rcut2;
      for(unsigned int p=ONIKA_CU_THREAD_IDX; p<n; p+=ONIKA_CU_BLOCK_SIZE)
      {
        const size_t i = base + p;
        const LJPackedPos a = m_pos[i];
        const unsigned int nn = m_count[i];
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for(unsigned int j=0;j<nn;j++)
        {
          const LJPackedPos b = m_pos[ m_nbh[ size_t(j) * m_stride + i ] ];
          Vec3d dr = { b.x - a.x , b.y - a.y , b.z - a.z };
          if constexpr ( HasXForm ) dr = m_xform.transformCoord( dr );
          const double d2 = dr.x*dr.x + dr.y*dr.y + dr.z*dr.z;
          if( d2 > 0.0 && d2 <= rcut2 )
          {
            // dE/dr / r = 24 eps ( (s/r)^6 - 2 (s/r)^12 ) / r^2, same as lennard_jones_force's pair_de/r
            const double inv_r2 = 1.0 / d2;
            const double s2 = sigma2 * inv_r2;
            const double s6 = s2 * s2 * s2;
            const double fpair = eps24 * ( s6 - 2.0 * s6 * s6 ) * inv_r2;
            sx += fpair * dr.x;
            sy += fpair * dr.y;
            sz += fpair * dr.z;
          }
        }
        fx[p] += sx;
        fy[p] += sy;
        fz[p] += sz;
      }
    }
  };

}

// GPU compatibility of the functors: must be declared before block_parallel_for is instantiated
namespace onika
{
  namespace parallel
  {
    template<class CellsT> struct BlockParallelForFunctorTraits< md::LJPackPositionsFunctor<CellsT> > { static inline constexpr bool CudaCompatible = true; };
    template<class CellsT, bool X> struct BlockParallelForFunctorTraits< md::LJForceEllFunctor<CellsT,X> > { static inline constexpr bool CudaCompatible = true; };
  }
}

namespace md
{
  using namespace exanb;

  template<
    class GridT,
    class = AssertGridHasFields< GridT, field::_fx ,field::_fy ,field::_fz >
    >
  class LennardJonesForceEll : public OperatorNode
  {
    ADD_SLOT( LennardJonesParms         , config          , INPUT        , REQUIRED , DocString{"Lennard-Jones potential parameters"} );
    ADD_SLOT( double                    , rcut            , INPUT        , 0.0 , DocString{"Cutoff distance"} );
    ADD_SLOT( exanb::GridChunkNeighbors , chunk_neighbors , INPUT        , exanb::GridChunkNeighbors{} , DocString{"neighbor list"} );
    ADD_SLOT( bool                      , ghost           , INPUT        , false , DocString{"Enables computation in ghost cells"});
    ADD_SLOT( Domain                    , domain          , INPUT        , REQUIRED , DocString{"Simulation domain"});
    ADD_SLOT( double                    , rcut_max        , INPUT_OUTPUT , 0.0 , DocString{"Updated max rcut"});
    ADD_SLOT( GridT                     , grid            , INPUT_OUTPUT , DocString{"Local sub-domain particles grid"} );
    ADD_SLOT( LJEllCache                , lj_ell_cache    , INPUT_OUTPUT , LJEllCache{} , DocString{"packed positions and ELL neighbor list, shared by all lennard_jones_force_ell of the graph"} );

  public:
    inline std::string documentation() const override final
    {
      return R"EOF(
Lennard-Jones forces, same physics and slots as lennard_jones_force (without experimental_ccb), with a
GPU-oriented layout: packed positions, transposed fixed-width neighbor lists decoded only when the
chunk neighbor lists are rebuilt, one thread per particle, r^2 formulation.
)EOF";
    }

    inline void execute () override final
    {
      using onika::parallel::block_parallel_for;
      using onika::parallel::ParallelExecutionSpace;
      using onika::parallel::BlockParallelForOptions;

      *rcut_max = std::max( *rcut , *rcut_max );
      const size_t ncells = grid->number_of_cells();
      if( ncells == 0 ) { return; }
      assert( chunk_neighbors->number_of_cells() == ncells );


      if( lj_ell_cache->m_state == nullptr ) lj_ell_cache->m_state = std::make_shared<LJEllState>();
      LJEllState & ell = * lj_ell_cache->m_state;

      const ssize_t gl = *ghost ? 0 : grid->ghost_layers();
      auto * pec_pack = parallel_execution_context("pack");
      const bool on_gpu = pec_pack->has_gpu_context() && pec_pack->m_cuda_ctx->has_devices();

      // 1. decode the chunk neighbor lists into the ELL list (only after a neighbor list rebuild, which also
      //    refreshes the grid's particle offsets)
      ell.m_nbh.update( *grid, *chunk_neighbors, gl, on_gpu, [this](){ return parallel_execution_context("nbh_build"); }, "lennard_jones_force_ell" );
      const size_t nall = grid->number_of_particles();
      const size_t * offset = grid->cell_particle_offset_data();
      const IJK dims = grid->dimension();
      auto cells = grid->cells();
      using CellsT = decltype(cells);
      ell.m_pos.reserve( nall , on_gpu );

      // 2. pack positions of all particles, ghosts included (every step)
      {
        if( on_gpu ) grid->check_cells_are_gpu_addressable();
        ParallelExecutionSpace<3> all_cells = { {0,0,0} , {dims.i,dims.j,dims.k} };
        block_parallel_for( all_cells, LJPackPositionsFunctor<CellsT>{ cells, offset, ell.m_pos.data(), dims }, pec_pack );
      }

      // 3. forces
      const LJR2Params p = { 24.0 * config->epsilon , config->sigma * config->sigma , (*rcut) * (*rcut) };
      ParallelExecutionSpace<3> force_cells = { {gl,gl,gl} , {dims.i-gl,dims.j-gl,dims.k-gl} };
      if( domain->xform_is_identity() )
      {
        block_parallel_for( force_cells, LJForceEllFunctor<CellsT,false>{ cells, offset, ell.m_pos.data(), ell.m_nbh.nbh(), ell.m_nbh.count(), ell.m_nbh.stride(), dims, p, LinearXForm{} },
                            parallel_execution_context("force") );
      }
      else
      {
        block_parallel_for( force_cells, LJForceEllFunctor<CellsT,true>{ cells, offset, ell.m_pos.data(), ell.m_nbh.nbh(), ell.m_nbh.count(), ell.m_nbh.stride(), dims, p, LinearXForm{ domain->xform() } },
                            parallel_execution_context("force") );
      }
    }
  };

  template<class GridT> using LennardJonesForceEllTmpl = LennardJonesForceEll<GridT>;

  // === register factories ===
  ONIKA_AUTORUN_INIT(lennard_jones_force)
  {
    OperatorNodeFactory::instance()->register_factory( "lennard_jones_force" , make_grid_variant_operator< LennardJonesForceTmpl > );
    OperatorNodeFactory::instance()->register_factory( "lennard_jones_force_ell" , make_grid_variant_operator< LennardJonesForceEllTmpl > );
  }

}

