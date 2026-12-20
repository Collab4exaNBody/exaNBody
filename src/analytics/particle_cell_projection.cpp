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

#include <onika/scg/operator.h>
#include <onika/scg/operator_slot.h>
#include <onika/scg/operator_factory.h>
#include <exanb/core/grid.h>
#include <exanb/core/make_grid_variant_operator.h>
#include <exanb/core/grid_particle_field_accessor.h>
#include <exanb/grid_cell_particles/grid_cell_values.h>
#include <exanb/compute/field_combiners.h>
#include <exanb/analytics/particle_cell_projection.h>

#include <regex>

//#include <exanb/compute/math_functors.h>
// allow field combiner to be processed as standard field
//ONIKA_DECLARE_FIELD_COMBINER( exanb, VelocityNorm2Combiner , vnorm2 , exanb::Vec3Norm2Functor , exanb::field::_vx , exanb::field::_vy , exanb::field::_vz )

namespace exanb
{

  template< class GridT >
  class ParticleCellProjection : public OperatorNode
  {
    using StringList = std::vector<std::string>;
    
    ADD_SLOT( GridT          , grid              , INPUT , REQUIRED );
    ADD_SLOT( double         , splat_size        , INPUT , REQUIRED , DocString{"Size of the particle shape: cube side (box), half-width (tent), knot spacing (quadratic), standard deviation (gaussian) or radius (sphere)"} );
    ADD_SLOT( std::string    , splat_kernel      , INPUT , std::string("box") , DocString{"Particle shape: box, tent (cic), quadratic (tsc), gaussian or sphere"} );
    ADD_SLOT( long           , grid_subdiv       , INPUT , 1 );
    ADD_SLOT( GridCellValues , grid_cell_values  , INPUT );
    ADD_SLOT( StringList     , fields            , INPUT , StringList({".*"}) , DocString{"List of regular expressions to select fields to project"} );

  public:

    // -----------------------------------------------
    inline void execute ()  override final
    {
      using namespace ParticleCellProjectionTools;
      if( grid->number_of_cells() == 0 ) return;

      ParticleCountCombiner count = {};
      VelocityVec3Combiner velocity = {};
      ForceVec3Combiner force = {};
      auto proj_fields = make_field_tuple_from_field_set( grid->field_set , count, velocity, force );
      auto field_selector = [flist = *fields] ( const std::string& name ) -> bool { for(const auto& f:flist) if( std::regex_match(name,std::regex(f)) ) return true; return false; } ;
      ProjectionKernel kernel = { ProjectionKernel::BOX , *splat_size };
      if( ! ProjectionKernel::from_string( *splat_kernel , kernel.m_type ) ) fatal_error() << "particle_cell_projection: unknown splat_kernel '"<< *splat_kernel <<"' (box, tent, quadratic, gaussian, sphere)" << std::endl;
      project_particle_fields_to_grid( ldbg, *grid, *grid_cell_values, *grid_subdiv, kernel, field_selector, proj_fields );
    }

    // -----------------------------------------------
    // -----------------------------------------------
    inline std::string documentation() const override final
    {
      return R"EOF(
Project particle quantities onto the sub-cells of the grid (grid_cell_values). Each particle is given a
shape (splat_kernel, splat_size) whose integral over a sub-cell is its weight there: the weights of a
particle sum to 1, so cell sums are conserved. Shapes: box (cube of side splat_size, the default),
tent (linear B-spline, cloud-in-cell, half-width splat_size), quadratic (quadratic B-spline, knot spacing
splat_size, half-width 1.5 splat_size), gaussian (standard deviation splat_size, truncated at 3 sigma),
sphere (uniform ball of radius splat_size). Contributions that land in ghost cells are summed back by
update_gcv_from_ghost; the shape half-width must not exceed the ghost layer thickness.
)EOF";
    }    

  };

  // === register factories ===
  ONIKA_AUTORUN_INIT(particle_cell_projection)
  {
    OperatorNodeFactory::instance()->register_factory("particle_cell_projection", make_grid_variant_operator< ParticleCellProjection > );
  }

}
