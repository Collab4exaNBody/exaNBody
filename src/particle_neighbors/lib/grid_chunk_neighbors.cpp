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
#include <exanb/particle_neighbors/chunk_neighbors.h>
#include <mutex>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <iostream>

namespace exanb
{
   
  GridChunkNeighborsData GridChunkNeighbors::data() const
  {
    require_streams();
    return m_cell_stream.data();
  }

  void GridChunkNeighbors::set_streams_left_empty( const std::string& builder_name )
  {
    m_streams_left_empty_by = builder_name;
  }

  void GridChunkNeighbors::require_streams() const
  {
    if( m_streams_left_empty_by.empty() ) return;
    onika::fatal_error() << "An operator needs the chunk neighbor lists, but they are empty: the neighbor lists were built by "
                         << m_streams_left_empty_by << ", in a format that this operator does not read." << std::endl
                         << "Without this error, it would see particles without neighbors. Use another neighbor list builder, "
                         << "for instance 'chunk_neighbors_impl: chunk_neighbors'." << std::endl;
  }
  
  GridChunkNeighborsData GridChunkNeighbors::device_data() const
  {
    using onika::memory::DeviceMirror;
    static constexpr size_t DynAlign = 64;
    require_streams();
    if( ! DeviceMirror::enabled() ) return nullptr;
    const size_t n = m_cell_stream.size();
    if( n == 0 ) return nullptr;

    static std::mutex s_mutex;
    std::lock_guard<std::mutex> lock( s_mutex );

    const size_t table_bytes = n * sizeof(uint16_t*);
    const bool current = m_device_cell_stream.is_current( m_build_id , m_cell_stream.data() , table_bytes );
    if( current && ! DeviceMirror::check_enabled() )
    {
      return reinterpret_cast<GridChunkNeighborsData>( m_device_cell_stream.device_ptr() );
    }

    // device layout : used part of the fixed stream pool, then the streams allocated out of it
    const uint8_t* pool_base = m_fixed_stream_pool.base_ptr();
    const size_t pool_bytes = ( pool_base != nullptr ) ? std::min( size_t(m_fixed_stream_pool.m_allocated) , size_t(m_fixed_stream_pool.m_capacity) ) * m_fixed_stream_pool.AllocGranularity : 0;
    std::vector<size_t> dyn_offset( n , 0 );
    size_t total_bytes = std::max( ( pool_bytes + DynAlign - 1 ) / DynAlign * DynAlign , DynAlign ); // never 0 : dyn_offset 0 means "in the pool"
    for(size_t i=0;i<n;i++)
    {
      if( m_cell_stream[i] != nullptr && ! m_fixed_stream_pool.contains( m_cell_stream[i] ) )
      {
        dyn_offset[i] = total_bytes;
        total_bytes += ( m_cell_stream_size[i] + DynAlign - 1 ) / DynAlign * DynAlign;
      }
    }

    // the streams allocated out of the pool are gathered in host memory first : one copy to the device instead of
    // one per cell
    const size_t dyn_base = std::max( ( pool_bytes + DynAlign - 1 ) / DynAlign * DynAlign , DynAlign );
    const size_t dyn_bytes = total_bytes - dyn_base;
    uint8_t* dyn_image = nullptr;
    if( dyn_bytes > 0 )
    {
      dyn_image = m_device_streams.scratch( dyn_bytes );
#     pragma omp parallel for schedule(static)
      for(size_t i=0;i<n;i++)
      {
        if( dyn_offset[i] != 0 )
        {
          const size_t sz = m_cell_stream_size[i];
          const size_t padded = ( sz + DynAlign - 1 ) / DynAlign * DynAlign;
          uint8_t* dst = dyn_image + ( dyn_offset[i] - dyn_base );
          std::memcpy( dst , m_cell_stream[i] , sz );
          std::memset( dst + sz , 0 , padded - sz );
        }
      }
    }

    if( current )
    {
      // debug check : streams must not have changed since the device copy was made
      const bool ok = m_device_streams.matches( pool_base , pool_bytes ) && m_device_streams.matches( dyn_image , dyn_bytes , dyn_base );
      if( ! ok )
      {
        std::cerr << "GridChunkNeighbors::device_data : device copy of the neighbor streams is stale" << std::endl;
        std::abort();
      }
      return reinterpret_cast<GridChunkNeighborsData>( m_device_cell_stream.device_ptr() );
    }

    const uint8_t* dev_base = reinterpret_cast<const uint8_t*>( m_device_streams.reserve( total_bytes ) );
    if( pool_bytes > 0 ) m_device_streams.upload( pool_base , pool_bytes );
    if( dyn_bytes > 0 ) m_device_streams.upload( dyn_image , dyn_bytes , dyn_base );
    const uint16_t** table = reinterpret_cast<const uint16_t**>( m_device_cell_stream.scratch( table_bytes ) );
    for(size_t i=0;i<n;i++)
    {
      const uint16_t* s = m_cell_stream[i];
      if( s == nullptr ) table[i] = nullptr;
      else if( dyn_offset[i] != 0 ) table[i] = reinterpret_cast<const uint16_t*>( dev_base + dyn_offset[i] );
      else table[i] = reinterpret_cast<const uint16_t*>( dev_base + ( reinterpret_cast<const uint8_t*>(s) - pool_base ) );
    }
    m_device_streams.tag( m_build_id , pool_base , total_bytes );
    return reinterpret_cast<GridChunkNeighborsData>( m_device_cell_stream.upload_scratch( m_build_id , m_cell_stream.data() , table_bytes ) );
  }

  const uint16_t * GridChunkNeighbors::cell_stream(size_t i) const
  {
    return m_cell_stream[i];
  }
  
  size_t GridChunkNeighbors::cell_stream_size(size_t i) const
  {
    return m_cell_stream_size[i];
  }

  size_t GridChunkNeighbors::number_of_cells() const
  {
    assert( m_cell_stream.size() == m_cell_stream_size.size() );
    return m_cell_stream.size();
  }

  void GridChunkNeighbors::update_stream_pool_hint()
  {
    size_t n = m_cell_stream_size.size();
    assert( n == m_cell_stream.size() );
    m_nb_dyn_alloc = 0;
    m_stream_pool_hint = 0;
    for(size_t i=0;i<n;i++)
    {
      m_stream_pool_hint += m_cell_stream_size[i];
      if( m_cell_stream[i]!=nullptr && ! m_fixed_stream_pool.contains(m_cell_stream[i]) )
      {
        ++ m_nb_dyn_alloc;
      }
    }
  }
  
  void GridChunkNeighbors::set_number_of_cells(size_t n)
  {
    clear();
    m_cell_stream.assign( n , nullptr );
    m_cell_stream_size.assign( n , 0 );
  }
  
  void GridChunkNeighbors::set_chunk_size( unsigned int )
  {
    m_chunk_size = 1;
  }
}


