// Prepended to kda_decode.metal: threadgroup row `y` steps slot `slot_off + y` with pre-projected low-rank gates
// (`a_pre_all`, `gate_pre_all`) and a stacked conv_state buffer, fitting 9 slots in 29 Metal bindings.
#define GATE5 0
#define PRE_AG 1
#define NO_STATE_SEQ 1
  const int slot_ = int(threadgroup_position_in_grid.y);
  const int gslot_ = int(consts[5]) + slot_;
  const device T* proj = proj_all + size_t(gslot_) * PROJ_W;
  const device T* a_pre = a_pre_all + size_t(gslot_) * QKV;
  const device T* gate_pre = gate_pre_all + size_t(gslot_) * QKV;
  device T* y = y_all + size_t(slot_) * QKV;
  const device T* conv_state = conv_state_all + size_t(gslot_) * (3 * 3 * QKV);
  device T* conv_state_out = conv_state_out_all + size_t(slot_) * (3 * 3 * QKV);
  const device ST* state_in = state_in_0;
  device ST* state_out = state_out_0;
  switch (slot_) {
    case 1: state_in = state_in_1; state_out = state_out_1; break;
    case 2: state_in = state_in_2; state_out = state_out_2; break;
    case 3: state_in = state_in_3; state_out = state_out_3; break;
    case 4: state_in = state_in_4; state_out = state_out_4; break;
    case 5: state_in = state_in_5; state_out = state_out_5; break;
    case 6: state_in = state_in_6; state_out = state_out_6; break;
    case 7: state_in = state_in_7; state_out = state_out_7; break;
    case 8: state_in = state_in_8; state_out = state_out_8; break;
    default: break;
  }
