"""Tests for native .otd/.ots deck parser, TOML sweeps, AI DesignAgent, and MCP tools."""

from pathlib import Path
import pytest

from simtcad.ai import DesignAgent, DesignGoal, OfflineHeuristicAdapter
from simtcad.deck import DeckParseError, parse_device_deck, parse_structure_deck, substitute_params
from simtcad.flow import run_deck_file
from simtcad.mcp_server import tool_design_device, tool_get_iv, tool_list_results, tool_run_deck


def test_native_deck_parser_and_param_substitution():
    ots_text = '''
    region "si" material="Silicon" box=(0.0, 0.0, 2.0, 0.5)
    profile "p_side" species="Acceptor" conc=@NA@ box=(0.0, 0.0, 1.0, 0.5)
    build_mesh nx_half=20 ny=3
    '''
    sdeck = parse_structure_deck(ots_text, params={"NA": "1.0e16"})
    assert len(sdeck.regions) == 1
    assert sdeck.profiles[0]["conc"] == 1.0e16
    assert sdeck.mesh_spec["nx_half"] == 20

    # Unresolved @param@ gives clear line/col DeckParseError
    with pytest.raises(DeckParseError) as exc:
        substitute_params("profile conc=@MISSING@", {})
    assert "MISSING" in str(exc.value)
    assert "Line 1" in str(exc.value)

    # Unknown section gives clear DeckParseError
    with pytest.raises(DeckParseError) as exc2:
        parse_device_deck("UnknownBlock { x = 1 }")
    assert "Unknown section" in str(exc2.value)


def test_flow_runner_toml_and_native_decks(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    res_otd = run_deck_file(repo_root / "decks" / "pn_diode_2d.otd", output_root=tmp_path)
    assert len(res_otd.nodes) == 1
    assert res_otd.nodes[0].converged
    assert Path(res_otd.nodes[0].csv_path).exists()

    # Verify MCP tools work cleanly against the generated results
    listed = tool_list_results(str(tmp_path))
    assert len(listed) >= 1
    iv = tool_get_iv(res_otd.nodes[0].csv_path)
    assert iv["n_points"] == 25
    assert "I_anode" in iv["columns"]


def test_ai_design_agent_offline_mosfet_vth():
    goal = DesignGoal.from_natural_language("Design an n-MOSFET with target Vth = 0.70 V", max_evals=5)
    assert goal.device_type == "mosfet"
    assert abs(goal.target_value - 0.70) < 1e-6

    agent = DesignAgent(llm=OfflineHeuristicAdapter())
    report = agent.design(goal)
    assert report.verified_by_physics_solver is True
    assert report.provider == "offline"
    assert report.best_error < 0.15
    assert "[device]" in report.toml_deck

    # Also test MCP tool wrapper
    mcp_out = tool_design_device("diode ideality 1.05", max_evals=4, provider="offline")
    assert mcp_out["verified_by_physics_solver"] is True
    assert mcp_out["device_type"] == "pn_diode"
