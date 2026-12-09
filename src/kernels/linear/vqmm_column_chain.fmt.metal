  {{
    float sj = s{d}; float bj = b{d};
    if constexpr (BITS == 4) {{
      for (int ki = 0; ki < 8; ++ki) {{
        float wv = float((p{d} >> (ki * 4)) & 0xFu) * sj + bj;
{s}      }}
    }} else if constexpr (BITS == 8) {{
      const uchar4 c0 = as_type<uchar4>(a{d}0);
      const uchar4 c1 = as_type<uchar4>(a{d}1);
      for (int ki = 0; ki < 4; ++ki) {{
        float wv = float(c0[ki]) * sj + bj;
{s}      }}
      for (int ki = 0; ki < 4; ++ki) {{
        float wv = float(c1[ki]) * sj + bj;
{s}      }}
    }} else if constexpr (BITS == 5) {{
      for (int ki = 0; ki < 8; ++ki) {{
        float wv = float(uint32_t((r{d} >> (ki * 5)) & 0x1Ful)) * sj + bj;
{s}      }}
    }} else {{
      for (int ki = 0; ki < 4; ++ki) {{
        float wv = float((a{d}0 >> (ki * 6)) & 0x3Fu) * sj + bj;
{s}      }}
      for (int ki = 0; ki < 4; ++ki) {{
        float wv = float((a{d}1 >> (ki * 6)) & 0x3Fu) * sj + bj;
{s}      }}
    }}
  }}
