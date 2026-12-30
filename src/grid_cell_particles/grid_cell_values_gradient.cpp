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
#include <onika/log.h>
#include <onika/math/basic_types.h>
#include <exanb/core/domain.h>
#include <exanb/core/position_long_term_backup.h>
#include <exanb/grid_cell_particles/grid_cell_values.h>
#include <cmath>

namespace exanb
{

  // Gradient of a grid_cell_values field by central differences between sub-cells.
  // Needs no particle grid (only the cell value layout and the domain): usable with any grid flavor.
  class GridCellValuesGradient : public OperatorNode
  {
    ADD_SLOT( Domain                 , domain           , INPUT , REQUIRED );
    ADD_SLOT( GridCellValues         , grid_cell_values , INPUT_OUTPUT , REQUIRED );
    ADD_SLOT( std::string            , field            , INPUT , REQUIRED , DocString{"Name of the cell value field to differentiate (any number of components per sub-cell)"} );
    ADD_SLOT( std::string            , gradient_field   , INPUT , std::string("") , DocString{"Name of the result (default: <field>_grad). Per sub-cell, component c of the field gives 3 values, d f_c / d x_j at index 3 c + j: the gradient of a vector is the Mat3 G_ij = d f_i / d x_j"} );
    ADD_SLOT( std::string            , normalize_by     , INPUT , std::string("") , DocString{"Optional scalar field n (e.g. count, mass): differentiate the mean f / n instead of the sum f"} );
    ADD_SLOT( double                 , min_normalization, INPUT , 0.5 , DocString{"Sub-cells with n below this value are empty: excluded from the differences (one-sided differences next to them), gradient 0 inside them"} );
    ADD_SLOT( bool                   , reference_frame  , INPUT , false , DocString{"Differentiate with respect to the reference coordinates X = xform_ref s (xform of backup_r_lt) instead of the current ones x = xform s: use when the particles were projected at their reference positions"} );
    ADD_SLOT( PositionLongTermBackup , backup_r_lt      , INPUT , OPTIONAL , DocString{"Reference xform (reference_frame: true)"} );

  public:
    inline void execute () override final
    {
      GridCellValues& gcv = *grid_cell_values;
      if( gcv.number_of_cells() == 0 ) return;
      if( ! gcv.has_field(*field) ) fatal_error() << "grid_cell_values_gradient: no cell value field '"<< *field <<"'" << std::endl;
      const std::string out_name = gradient_field->empty() ? ( *field + "_grad" ) : *gradient_field;
      const GridCellField in_f = gcv.field(*field);
      const ssize_t subdiv = in_f.m_subdiv;
      const ssize_t nsub = subdiv * subdiv * subdiv;
      const ssize_t ncomp = in_f.m_components / nsub;

      const bool has_norm = ! normalize_by->empty();
      if( has_norm )
      {
        if( ! gcv.has_field(*normalize_by) ) fatal_error() << "grid_cell_values_gradient: no cell value field '"<< *normalize_by <<"'" << std::endl;
        const GridCellField& nf = gcv.field(*normalize_by);
        if( ssize_t(nf.m_subdiv) != subdiv || ssize_t(nf.m_components) != nsub ) fatal_error() << "grid_cell_values_gradient: '"<< *normalize_by <<"' must be a scalar field with the subdivision of '"<< *field <<"'" << std::endl;
      }
      if( gcv.has_field(out_name) )
      {
        const GridCellField& of = gcv.field(out_name);
        if( ssize_t(of.m_subdiv) != subdiv || ssize_t(of.m_components) != nsub * ncomp * 3 ) fatal_error() << "grid_cell_values_gradient: existing field '"<< out_name <<"' has the wrong size" << std::endl;
      }
      else gcv.add_field( out_name , subdiv , ncomp * 3 );        // may reallocate: take the pointers after

      // grid space s -> physical coordinates: d f / d x_j = sum_k d f / d s_k (xform^-1)_kj
      Mat3d xf = domain->xform();
      if( *reference_frame )
      {
        if( ! backup_r_lt.has_value() ) fatal_error() << "grid_cell_values_gradient: reference_frame needs backup_r_lt" << std::endl;
        xf = backup_r_lt->m_xform;
      }
      const Mat3d ixf = inverse( xf );
      const double ix[3][3] = { { ixf.m11, ixf.m12, ixf.m13 } , { ixf.m21, ixf.m22, ixf.m23 } , { ixf.m31, ixf.m32, ixf.m33 } };

      const IJK dims = gcv.grid_dims();
      const ssize_t gl = gcv.ghost_layers();
      const double h = domain->cell_size() / subdiv;                  // sub-cell size, grid space
      const size_t stride = gcv.components();
      const double* __restrict__ in = gcv.field_data(*field).m_data_ptr;
      const double* __restrict__ nrm = has_norm ? gcv.field_data(*normalize_by).m_data_ptr : nullptr;
      double* __restrict__ out = gcv.field_data(out_name).m_data_ptr;
      const double nmin = *min_normalization;
      const ssize_t gdim[3] = { dims.i * subdiv , dims.j * subdiv , dims.k * subdiv };  // sub-cells, ghosts included

      // value index of global sub-cell g (ghost layers included), -1 outside
      auto locate = [&]( const ssize_t g[3] , ssize_t& cell_i , ssize_t& sub_i ) -> bool
      {
        for(int d=0;d<3;d++) if( g[d] < 0 || g[d] >= gdim[d] ) return false;
        const IJK c = { g[0] / subdiv , g[1] / subdiv , g[2] / subdiv };
        const IJK s = { g[0] - c.i * subdiv , g[1] - c.j * subdiv , g[2] - c.k * subdiv };
        cell_i = grid_ijk_to_index( dims , c );
        sub_i = grid_ijk_to_index( IJK{subdiv,subdiv,subdiv} , s );
        return true;
      };
      auto valid = [&]( ssize_t cell_i , ssize_t sub_i ) -> bool { return ! has_norm || nrm[ cell_i * stride + sub_i ] >= nmin; };
      auto value = [&]( ssize_t cell_i , ssize_t sub_i , ssize_t c ) -> double
      {
        const double v = in[ cell_i * stride + sub_i * ncomp + c ];
        return has_norm ? v / nrm[ cell_i * stride + sub_i ] : v;
      };

      long n_one_sided = 0;
#     pragma omp parallel for collapse(3) schedule(static) reduction(+:n_one_sided)
      for(ssize_t gk=0; gk<gdim[2]; gk++)
      for(ssize_t gj=0; gj<gdim[1]; gj++)
      for(ssize_t gi=0; gi<gdim[0]; gi++)
      {
        const ssize_t g[3] = { gi, gj, gk };
        ssize_t ci, si;
        locate( g , ci , si );
        double* o = out + ci * stride + si * ncomp * 3;
        for(ssize_t k=0;k<ncomp*3;k++) o[k] = 0.0;
        // owned sub-cells only; the ghost sub-cells are the neighbours
        bool owned = true;
        for(int d=0;d<3;d++) if( g[d] < gl*subdiv || g[d] >= gdim[d] - gl*subdiv ) owned = false;
        if( ! owned || ! valid(ci,si) ) continue;
        for(int d=0;d<3;d++)                                         // grid-space derivative along s_d
        {
          ssize_t gp[3] = { gi, gj, gk }, gm[3] = { gi, gj, gk };
          gp[d] += 1; gm[d] -= 1;
          ssize_t cp, sp, cm, sm;
          const bool vp = locate( gp , cp , sp ) && valid(cp,sp);
          const bool vm = locate( gm , cm , sm ) && valid(cm,sm);
          if( vp != vm ) ++ n_one_sided;
          for(ssize_t c=0;c<ncomp;c++)
          {
            double ds = 0.0;
            if( vp && vm ) ds = ( value(cp,sp,c) - value(cm,sm,c) ) / ( 2.0 * h );
            else if( vp ) ds = ( value(cp,sp,c) - value(ci,si,c) ) / h;
            else if( vm ) ds = ( value(ci,si,c) - value(cm,sm,c) ) / h;
            for(int j=0;j<3;j++) o[ c*3 + j ] += ds * ix[d][j];
          }
        }
      }
      ldbg << "grid_cell_values_gradient: "<< *field <<" ("<<ncomp<<" comp.) -> "<< out_name <<", one-sided differences: "<< n_one_sided << std::endl;
    }

    inline std::string documentation() const override final
    {
      return R"EOF(
Gradient of a grid_cell_values field (sum per sub-cell, e.g. from particle_cell_projection), by central
differences between neighbouring sub-cells, with respect to the physical coordinates (current: domain
xform, or reference: xform of backup_r_lt with reference_frame: true). With normalize_by, the
differentiated quantity is the sub-cell mean f / n (e.g. n = count: mean displacement); sub-cells with
n < min_normalization are skipped and their neighbours use one-sided differences.

The neighbours of the sub-cells at the sub-domain boundary are ghost sub-cells: their values must be the
owner's. After a projection, run update_gcv_from_ghost (sums the ghost deposits into the owners) and
then a ghost update that carries the cell values (e.g. ghost_update_opt), before this operator.

Result, per sub-cell: d f_c / d x_j at index 3 c + j (for a vector field, the Mat3 G_ij = d f_i / d x_j,
row-major). Ghost sub-cells get 0.
)EOF";
    }
  };

  ONIKA_AUTORUN_INIT(grid_cell_values_gradient)
  {
    OperatorNodeFactory::instance()->register_factory( "grid_cell_values_gradient", make_simple_operator< GridCellValuesGradient > );
  }

}
