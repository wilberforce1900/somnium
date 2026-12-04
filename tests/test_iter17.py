"""Tests for ITER17 slot memory organ and grid delayed-cue runner."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_make_batch_structure():
    import experiments.memory.run_iter17 as R

    gen = torch.Generator().manual_seed(0)
    obs, y = R.make_batch(16, 5, gen, torch.device("cpu"))
    assert obs.shape == (16, R.N_CUES + 5 + 1, R.D_IN)
    # Cue steps: 1 cell active, 1 class active, cue_flag=1, query_flag=0
    assert torch.all(obs[:, :R.N_CUES, :R.N_CELLS].sum(-1) == 1)
    assert torch.all(obs[:, :R.N_CUES, R.N_CELLS:R.N_CELLS + R.N_CLS].sum(-1) == 1)
    assert torch.all(obs[:, :R.N_CUES, R.N_CELLS + R.N_CLS] == 1)
    assert torch.all(obs[:, :R.N_CUES, R.N_CELLS + R.N_CLS + 1] == 0)
    # Cue cells are distinct within each batch item
    cue_cells = obs[:, :R.N_CUES, :R.N_CELLS].argmax(-1)
    for b in range(16):
        assert len(set(cue_cells[b].tolist())) == R.N_CUES
    # Query step: query cell matches one of the cue cells, and label matches its class
    q_cell = obs[:, -1, :R.N_CELLS].argmax(-1)
    assert torch.all(obs[:, -1, R.N_CELLS:R.N_CELLS + R.N_CLS].sum(-1) == 0)
    assert torch.all(obs[:, -1, -1] == 1)
    for b in range(16):
        m = (cue_cells[b] == q_cell[b]).nonzero(as_tuple=False).item()
        expected_cls = obs[b, m, R.N_CELLS:R.N_CELLS + R.N_CLS].argmax().item()
        assert y[b].item() == expected_cls


def test_slot_memory_write_and_read():
    from src.memory import SlotMemory

    torch.manual_seed(0)
    m = SlotMemory(n_slots=4, d_ctrl=6, d_val=3, d_m=5)
    mem = m.init_state(2, torch.zeros(2, 6))
    assert mem.shape == (2, 4, 5)
    ctrl = torch.randn(2, 6)
    mem2, g = m.write(mem, ctrl, torch.randn(2, 3))
    assert g.shape == (2, 1)
    assert mem2.abs().sum() > 0
    r = m.read(mem2, ctrl)
    assert r.shape == (2, 5)


def test_param_matching_close():
    import experiments.memory.run_iter17 as R

    mem = R.CueModel(d_h=64, d_e=32, n_slots=16, d_m=32)
    p_mem = R.n_params(mem)
    d_h = R.matched_base_dh(p_mem, 32)
    p_base = R.n_params(R.CueModel(d_h=d_h, d_e=32, n_slots=0))
    assert abs(p_base - p_mem) / p_mem < 0.02


def test_cue_model_grads_flow_to_memory():
    import experiments.memory.run_iter17 as R

    torch.manual_seed(0)
    model = R.CueModel(d_h=16, d_e=8, n_slots=4, d_m=8)
    obs, y = R.make_batch(8, 3, torch.Generator().manual_seed(1), torch.device("cpu"))
    logits, gates = model(obs)
    assert logits.shape == (8, R.N_CLS)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert model.memory.val.weight.grad is not None
    assert model.memory.val.weight.grad.abs().sum() > 0
    assert 0.0 <= gates["gate_cue"] <= 1.0


def test_run_iter17_tiny_and_resume(tmp_path, monkeypatch):
    import experiments.memory.run_iter17 as R

    monkeypatch.setattr(R, "OUT", tmp_path)
    monkeypatch.setattr(R, "TRAIN_DELAYS", (2, 4))
    monkeypatch.setattr(R, "EVAL_DELAYS", (2, 32, 64))
    rec = R.run_iter17(0, torch.device("cpu"), steps=4, batch=8, d_h_mem=16,
                       d_e=8, n_slots=4, d_m=8, n_eval=64, save_every=2)
    final = tmp_path / "iter17_cue_s0.final.json"
    assert final.is_file()
    assert not (tmp_path / "iter17_cue_s0.ckpt.pt").exists()
    loaded = json.loads(final.read_text(encoding="utf-8"))
    for key in ("ratio_64", "ratio_32", "delta_acc_64", "delta_acc_2",
                "params_rel_diff", "acc_base", "acc_mem",
                "gate_cue_d64", "gate_rest_d64"):
        assert key in loaded
    assert rec["params_mem"] > 0
