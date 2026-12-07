// Prepended to kda_decode.metal: threadgroup row `y` steps slot `y`, the one-slot body's buffer names pointing at
// that slot's own conv and recurrent state, so up to four sequences take one token in one launch.
#define GATE5 0
  const int slot_ = int(threadgroup_position_in_grid.y);
  const device T* proj = proj_all + slot_ * PROJ_W;
  device T* y = y_all + slot_ * QKV;
  const device T* conv_state = slot_ == 0 ? conv_state_0 : slot_ == 1 ? conv_state_1 : slot_ == 2 ? conv_state_2 : conv_state_3;
  const device float* state_in = slot_ == 0 ? state_in_0 : slot_ == 1 ? state_in_1 : slot_ == 2 ? state_in_2 : state_in_3;
  device T* conv_state_out = slot_ == 0 ? conv_state_out_0 : slot_ == 1 ? conv_state_out_1 : slot_ == 2 ? conv_state_out_2 : conv_state_out_3;
  device float* state_out = slot_ == 0 ? state_out_0 : slot_ == 1 ? state_out_1 : slot_ == 2 ? state_out_2 : state_out_3;
