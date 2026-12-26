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

#include <exanb/core/parallel_grid_algorithm.h>
#include <exanb/grid_cell_particles/grid_cell_values.h>
#include <exanb/grid_cell_particles/grid_cell_values_utils.h>
#include <exanb/core/grid_particle_field_accessor.h>
#include <onika/math/quaternion_operators.h>
#include <onika/cuda/cuda.h>
#include <exanb/grid_cell_particles/projection_kernel.h>
#include <algorithm>
#include <cmath>

namespace exanb
{

  namespace ParticleCellProjectionTools
  {
    using namespace GridCellValuesUtils;    

    struct CreateCellValueField
    {
      GridCellValues& m_cell_values;
      std::function<bool(const std::string&)> m_field_selector;
      const ssize_t m_subdiv = 1;

      template<class GridT, class FidT>
      inline void operator () ( GridT& grid , const FidT& proj_field)
      {
        using field_type = typename FidT::value_type;
        if constexpr ( type_support_weighting_v<field_type> )
        {
          unsigned int ncomp = 1;
          if constexpr ( std::is_same_v<field_type,Vec3d> ) ncomp=3;
          if constexpr ( std::is_same_v<field_type,IJK>   ) ncomp=3;
          if constexpr ( std::is_same_v<field_type,Mat3d> ) ncomp=9;
          const auto name = proj_field.short_name();
          if( m_field_selector(name) )
          {
            if( ! m_cell_values.has_field(name) )
            {
              ldbg << "Add field "<<name<<std::endl;
              m_cell_values.add_field(name, m_subdiv , ncomp );
            }
          }
        }
        else
        {
          ldbg << "Field " << proj_field.short_name() << " ignored (not projectable)" << std::endl;
        }
      }
    };

    struct CollectCellValueFieldToAdd
    {
      GridCellValues& m_cell_values;
      std::vector< AddCellFieldInfo >& m_fields_to_add;
      std::function<bool(const std::string&)> m_field_selector;
      const ssize_t m_subdiv = 1;

      template<class GridT, class FidT>
      inline void operator () ( GridT& grid , const FidT& proj_field)
      {
        using field_type = typename FidT::value_type;
        if constexpr ( type_support_weighting_v<field_type> )
        {
          unsigned int ncomp = 1;
          if constexpr ( std::is_same_v<field_type,Vec3d> ) ncomp=3;
          if constexpr ( std::is_same_v<field_type,IJK>   ) ncomp=3;
          if constexpr ( std::is_same_v<field_type,Mat3d> ) ncomp=9;
          const auto name = proj_field.short_name();
          if( m_field_selector(name) )
          {
            if( ! m_cell_values.has_field(name) )
            {
              ldbg << "Add field "<<name<<std::endl;
              //m_cell_values.add_field(name, m_subdiv , ncomp );
              m_fields_to_add.push_back( { name, static_cast<size_t>(m_subdiv), ncomp } );
            }
          }
        }
        else
        {
          ldbg << "Field " << proj_field.short_name() << " ignored (not projectable)" << std::endl;
        }
      }
    };


    template<class CellsT>
    struct ProjectCellValueField
    {
      const CellsT m_cells_acc;
      GridCellValues& m_cell_values;
      std::function<bool(const std::string&)> m_field_selector;
      const ProjectionKernel m_kernel = {};
      const ssize_t m_subdiv = 1;

      static constexpr int MAX_STENCIL = 8;   // sub-cells reached on each side of the particle's sub-cell

      static inline ssize_t floor_div( ssize_t a, ssize_t b ) { return ( a >= 0 ) ? ( a / b ) : ( - ( (-a + b - 1) / b ) ); }

      template<class GridT, class FidT >
      inline void operator () ( GridT& grid , const FidT& proj_field )
      {
        using field_type = typename FidT::value_type;
        if constexpr ( type_support_weighting_v<field_type> )
        {
          using const_ncomp = std::integral_constant<unsigned int
                , ( std::is_same_v<field_type,Vec3d> || std::is_same_v<field_type,IJK> ) ? 3
                : ( std::is_same_v<field_type,Mat3d> ? 9
                : ( std::is_same_v<field_type,Quaternion> ? 4
                : ( std::is_arithmetic_v<field_type> ? 1 : 0 ) ) ) >;
          static constexpr unsigned int ncomp = const_ncomp::value;

          auto cells = grid.cells();
          const IJK dims = grid.dimension();
          const ssize_t gl = grid.ghost_layers();
          const IJK dims_no_gl = dims - 2*gl;
          const double cell_size = grid.cell_size();
          const double subcell_size = cell_size / m_subdiv;
          const ssize_t subdiv = m_subdiv;
          const ProjectionKernel kernel = m_kernel;
          const Vec3d grid_origin = grid.cell_position( IJK{0,0,0} );

          // sub-cells reached on each side of the particle's sub-cell
          const double hw = kernel.half_width();
          int ns = static_cast<int>( std::ceil( hw / subcell_size - 1.e-12 ) );
          if( ns > MAX_STENCIL )
          {
            lerr << "Warning: projection kernel half-width ("<<hw<<") spans more than "<<MAX_STENCIL<<" sub-cells, truncated (and renormalized)"<<std::endl;
            ns = MAX_STENCIL;
          }
          if( hw > gl * cell_size )
          {
            lerr << "Warning: projection kernel half-width ("<<hw<<") > ghost layer thickness ("<<gl*cell_size<<"), contributions beyond the ghost layers are lost"<<std::endl;
          }
          const bool truncated = ( ns * subcell_size < hw - 1.e-12 );
          const bool normalize = kernel.needs_normalization() || truncated;

          const auto name = proj_field.short_name();
          if( m_field_selector(name) )
          {
            ldbg << "Project field "<<name<<" (kernel "<<ProjectionKernel::name(kernel.m_type)<<", size "<<kernel.m_size<<", stencil +/-"<<ns<<" sub-cells)"<<std::endl;
            double * __restrict__ ptr = nullptr;
            assert( size_t(m_subdiv) == m_cell_values.field(name).m_subdiv );
            assert( size_t(m_subdiv * m_subdiv * m_subdiv * ncomp) == m_cell_values.field(name).m_components );
            auto accessor = m_cell_values.field_data(name);
            ptr = accessor.m_data_ptr;
            const size_t stride = accessor.m_stride;

            if( ncomp == 0 )
            {
              lerr << "Warning: Selected field "<<name<<" cannot be projected to cell values, it will be set to 0" << std::endl;
            }

            auto deposit = [ptr,stride]( ssize_t cell_i, ssize_t subcell_i, const auto& c )
            {
              [[maybe_unused]] double * __restrict__ p = ptr + cell_i * stride + subcell_i * ncomp;
              if constexpr ( ncomp == 1 )
              {
#               pragma omp atomic update
                p[0] += c;
              }
              if constexpr ( ncomp == 3 )
              {
#               pragma omp atomic update
                p[0] += c.x;
#               pragma omp atomic update
                p[1] += c.y;
#               pragma omp atomic update
                p[2] += c.z;
              }
              if constexpr ( ncomp == 4 )
              {
#               pragma omp atomic update
                p[0] += c.w;
#               pragma omp atomic update
                p[1] += c.x;
#               pragma omp atomic update
                p[2] += c.y;
#               pragma omp atomic update
                p[3] += c.z;
              }
              if constexpr ( ncomp == 9 )
              {
#               pragma omp atomic update
                p[0] += c.m11;
#               pragma omp atomic update
                p[1] += c.m12;
#               pragma omp atomic update
                p[2] += c.m13;
#               pragma omp atomic update
                p[3] += c.m21;
#               pragma omp atomic update
                p[4] += c.m22;
#               pragma omp atomic update
                p[5] += c.m23;
#               pragma omp atomic update
                p[6] += c.m31;
#               pragma omp atomic update
                p[7] += c.m32;
#               pragma omp atomic update
                p[8] += c.m33;
              }
            };

#           pragma omp parallel
            {
#             pragma omp for schedule(static)
              for(ssize_t i = 0; i < dims.i*dims.j*dims.k; ++i)
              {
                for(ssize_t j = 0; j < m_subdiv*m_subdiv*m_subdiv; ++j)
                {
                  size_t index = i * stride + j * ncomp;
                  for(unsigned int k=0;k<ncomp;k++) ptr[ index + k ] = 0.0;
                }
              }

              GRID_OMP_FOR_BEGIN(dims_no_gl,i_no_gl,cell_loc_no_gl, schedule(dynamic) )
              {
                const IJK cell_loc = cell_loc_no_gl + gl;
                const size_t i = grid_ijk_to_index( dims , cell_loc );
                const auto* __restrict__ rx = cells[i][field::rx];
                const auto* __restrict__ ry = cells[i][field::ry];
                const auto* __restrict__ rz = cells[i][field::rz];
                const unsigned int n = cells[i].size();
                double w1[3][2*MAX_STENCIL+1];
                for(unsigned int j=0;j<n;j++)
                {
                  // particle position relative to the grid origin, and its sub-cell in global sub-cell indices
                  const double rg[3] = { rx[j]-grid_origin.x , ry[j]-grid_origin.y , rz[j]-grid_origin.z };
                  ssize_t c0[3];
                  for(int d=0;d<3;d++) c0[d] = static_cast<ssize_t>( std::floor( rg[d] / subcell_size ) );

                  // 1D weights (separable shapes), or the total overlap for the normalization (sphere)
                  double total = 1.0;
                  if( kernel.separable() )
                  {
                    for(int d=0;d<3;d++)
                    {
                      double sum = 0.0;
                      for(int o=-ns;o<=ns;o++)
                      {
                        const double x0 = (c0[d]+o) * subcell_size - rg[d];
                        w1[d][o+ns] = kernel.weight1( x0 , x0 + subcell_size );
                        sum += w1[d][o+ns];
                      }
                      if( normalize && sum > 0.0 ) for(int o=-ns;o<=ns;o++) w1[d][o+ns] /= sum;
                    }
                  }
                  else
                  {
                    total = 0.0;
                    for(int ok=-ns;ok<=ns;ok++) for(int oj=-ns;oj<=ns;oj++) for(int oi=-ns;oi<=ns;oi++)
                    {
                      const double lo[3] = { (c0[0]+oi)*subcell_size-rg[0] , (c0[1]+oj)*subcell_size-rg[1] , (c0[2]+ok)*subcell_size-rg[2] };
                      const double hi[3] = { lo[0]+subcell_size , lo[1]+subcell_size , lo[2]+subcell_size };
                      total += kernel.sphere_overlap( lo , hi );
                    }
                    if( total <= 0.0 ) total = 1.0;
                  }

                  [[maybe_unused]] field_type value{};
                  if constexpr ( ncomp > 0 ) value = m_cells_acc[i][proj_field][j];

                  for(int ok=-ns;ok<=ns;ok++)
                  for(int oj=-ns;oj<=ns;oj++)
                  for(int oi=-ns;oi<=ns;oi++)
                  {
                    double w = 0.0;
                    if( kernel.separable() ) w = w1[0][oi+ns] * w1[1][oj+ns] * w1[2][ok+ns];
                    else
                    {
                      const double lo[3] = { (c0[0]+oi)*subcell_size-rg[0] , (c0[1]+oj)*subcell_size-rg[1] , (c0[2]+ok)*subcell_size-rg[2] };
                      const double hi[3] = { lo[0]+subcell_size , lo[1]+subcell_size , lo[2]+subcell_size };
                      w = kernel.sphere_overlap( lo , hi ) / total;
                    }
                    if( w <= 0.0 ) continue;
                    const ssize_t g[3] = { c0[0]+oi , c0[1]+oj , c0[2]+ok };
                    const IJK nbh_cell_loc = { floor_div(g[0],subdiv) , floor_div(g[1],subdiv) , floor_div(g[2],subdiv) };
                    if( ! grid.contains(nbh_cell_loc) ) continue;
                    const IJK nbh_subcell_loc = { g[0]-nbh_cell_loc.i*subdiv , g[1]-nbh_cell_loc.j*subdiv , g[2]-nbh_cell_loc.k*subdiv };
                    const ssize_t nbh_cell_i = grid_ijk_to_index( dims , nbh_cell_loc );
                    const ssize_t nbh_subcell_i = grid_ijk_to_index( IJK{subdiv,subdiv,subdiv} , nbh_subcell_loc );
                    if constexpr ( ncomp > 0 ) deposit( nbh_cell_i , nbh_subcell_i , value * w );
                  }
                }
              }
              GRID_OMP_FOR_END;
            }
          }
        }// if type support weighting
      }
    };

    template<class LDBGT, class GridT, class FieldAccessorTupleT>
    inline void project_particle_fields_to_grid(
        LDBGT& ldbg
      , GridT& grid
      , GridCellValues& grid_cell_values
      , long grid_subdiv
      , const ProjectionKernel& kernel
      , std::function<bool(const std::string&)> field_selector
      , const FieldAccessorTupleT & grid_fields )
    {

      ldbg << "Available fields for particle / grid rojection : ";
      print_field_tuple(ldbg,grid_fields);
      ldbg << std::endl;

      // create cell value fields
      std::vector<AddCellFieldInfo> fields_to_add;
      CollectCellValueFieldToAdd collect_fields = {grid_cell_values,fields_to_add,field_selector,grid_subdiv};
      apply_grid_field_tuple( grid, collect_fields , grid_fields );
      ldbg << "add "<< fields_to_add.size() << " cell fields :"<<std::endl;
      for(const auto& f:fields_to_add) ldbg << "\t" << f.m_name<<std::endl;
      grid_cell_values.add_fields( fields_to_add );

      auto cells = grid.cells_accessor();
      ProjectCellValueField<decltype(cells)> fields_projector = { cells , grid_cell_values,field_selector,kernel,grid_subdiv};
      apply_grid_field_tuple( grid, fields_projector , grid_fields );
    }

    // historical interface: cube of side splat_size
    template<class LDBGT, class GridT, class FieldAccessorTupleT>
    inline void project_particle_fields_to_grid(
        LDBGT& ldbg
      , GridT& grid
      , GridCellValues& grid_cell_values
      , long grid_subdiv
      , double splat_size
      , std::function<bool(const std::string&)> field_selector
      , const FieldAccessorTupleT & grid_fields )
    {
      project_particle_fields_to_grid( ldbg, grid, grid_cell_values, grid_subdiv, ProjectionKernel{ ProjectionKernel::BOX , splat_size }, field_selector, grid_fields );
    }

  } // ParticleCellProjectionTools

} // ecanb
