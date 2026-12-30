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

#include <onika/cuda/cuda.h>
#include <cmath>
#include <string>
#include <algorithm>

namespace exanb
{

  /*
   * Shape given to a particle when it is spread over grid sub-cells. The weight of a sub-cell is the
   * integral of the (unit-mass) shape over the sub-cell, so that the weights of a particle sum to 1 over
   * the grid and cell sums are conserved (counts, mass, momentum, energy ...).
   *
   *  BOX        cube of side `size` (the historical splat)
   *  TENT       separable linear B-spline (cloud-in-cell), half-width `size`
   *  QUADRATIC  separable quadratic B-spline (triangular-shaped cloud), knot spacing `size`, half-width 1.5 size
   *  GAUSSIAN   separable Gaussian of standard deviation `size`, truncated at 3 size and renormalized
   *  SPHERE     uniform ball of radius `size` (not separable: sub-cell overlap by midpoint quadrature,
   *             renormalized), e.g. to match a spherical averaging volume of a stress calculation
   */
  struct ProjectionKernel
  {
    enum Type : int { BOX=0, TENT=1, QUADRATIC=2, GAUSSIAN=3, SPHERE=4 };
    Type m_type = BOX;
    double m_size = 1.0;
    int m_sphere_quadrature = 4;   // points per direction and per sub-cell (SPHERE only)

    static inline bool from_string( const std::string& s, Type& t )
    {
      if( s=="box" ) { t=BOX; return true; }
      if( s=="tent" || s=="cic" || s=="linear" ) { t=TENT; return true; }
      if( s=="quadratic" || s=="tsc" ) { t=QUADRATIC; return true; }
      if( s=="gaussian" ) { t=GAUSSIAN; return true; }
      if( s=="sphere" ) { t=SPHERE; return true; }
      return false;
    }
    static inline const char* name( Type t )
    {
      switch(t) { case BOX: return "box"; case TENT: return "tent"; case QUADRATIC: return "quadratic"; case GAUSSIAN: return "gaussian"; case SPHERE: return "sphere"; }
      return "?";
    }

    // distance beyond which the shape is zero
    ONIKA_HOST_DEVICE_FUNC inline double half_width() const
    {
      switch(m_type)
      {
        case BOX       : return 0.5 * m_size;
        case TENT      : return m_size;
        case QUADRATIC : return 1.5 * m_size;
        case GAUSSIAN  : return 3.0 * m_size;
        case SPHERE    : return m_size;
      }
      return m_size;
    }

    ONIKA_HOST_DEVICE_FUNC inline bool separable() const { return m_type != SPHERE; }
    ONIKA_HOST_DEVICE_FUNC inline bool needs_normalization() const { return m_type == GAUSSIAN || m_type == SPHERE; }

    // cumulative distribution of the 1D (separable) shape at x (particle at 0)
    ONIKA_HOST_DEVICE_FUNC inline double cdf1( double x ) const
    {
      const double a = m_size;
      switch(m_type)
      {
        case BOX :
          return std::clamp( x / a + 0.5 , 0.0 , 1.0 );
        case TENT :
          if( x <= -a ) return 0.0;
          if( x >= a ) return 1.0;
          if( x <= 0.0 ) return 0.5 * (x+a) * (x+a) / (a*a);
          return 1.0 - 0.5 * (a-x) * (a-x) / (a*a);
        case QUADRATIC :
        {
          const double t = x / a;
          if( t <= -1.5 ) return 0.0;
          if( t >= 1.5 ) return 1.0;
          if( t <= -0.5 ) return (t+1.5)*(t+1.5)*(t+1.5) / 6.0;
          if( t <= 0.5 ) return 1.0/6.0 + 0.75*(t+0.5) - (t*t*t + 0.125) / 3.0;
          return 1.0 - (1.5-t)*(1.5-t)*(1.5-t) / 6.0;
        }
        case GAUSSIAN :
        {
          const double xc = std::clamp( x , -3.0*a , 3.0*a );
          return 0.5 * ( 1.0 + std::erf( xc / ( a * M_SQRT2 ) ) );
        }
        case SPHERE : break;
      }
      return 0.0;
    }

    // weight of the 1D interval [x0,x1] (particle at 0), separable shapes
    ONIKA_HOST_DEVICE_FUNC inline double weight1( double x0, double x1 ) const
    {
      return cdf1(x1) - cdf1(x0);
    }

    // unnormalized overlap fraction of the box [lo,hi] (particle at 0) with the ball, SPHERE only
    ONIKA_HOST_DEVICE_FUNC inline double sphere_overlap( const double lo[3], const double hi[3] ) const
    {
      const double r2 = m_size * m_size;
      // quick rejection / acceptance with the nearest and farthest points of the box
      double dmin2 = 0.0, dmax2 = 0.0;
      for(int d=0;d<3;d++)
      {
        const double n = std::clamp( 0.0 , lo[d] , hi[d] );
        dmin2 += n*n;
        const double f = std::max( std::abs(lo[d]) , std::abs(hi[d]) );
        dmax2 += f*f;
      }
      if( dmin2 >= r2 ) return 0.0;
      if( dmax2 <= r2 ) return 1.0;
      const int q = m_sphere_quadrature;
      int inside = 0;
      for(int k=0;k<q;k++)
      {
        const double z = lo[2] + (k+0.5) * (hi[2]-lo[2]) / q;
        for(int j=0;j<q;j++)
        {
          const double y = lo[1] + (j+0.5) * (hi[1]-lo[1]) / q;
          for(int i=0;i<q;i++)
          {
            const double x = lo[0] + (i+0.5) * (hi[0]-lo[0]) / q;
            inside += ( x*x + y*y + z*z < r2 );
          }
        }
      }
      return double(inside) / double(q*q*q);
    }
  };

}
