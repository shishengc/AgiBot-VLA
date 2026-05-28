import asyncio
import json
import os
import pathlib
import urllib.request

import numpy as np
from openpi_client import msgpack_numpy
import pytest
import websockets.asyncio.client as _client
import websockets.asyncio.server as _server

from scripts import serve_corobot_policy

LIVE_TEST_ENV = "COROBOT_LIVE_TEST"
LIVE_APP_URL_ENV = "COROBOT_APP_URL"
LIVE_POLICY_HOST_ENV = "COROBOT_POLICY_HOST"
LIVE_POLICY_PORT_ENV = "COROBOT_POLICY_PORT"
LIVE_CAPTURE_DIR_ENV = "COROBOT_CAPTURE_DIR"
LIVE_INPUT_MSGPACK_ENV = "COROBOT_INPUT_MSGPACK"
LIVE_INPUT_JSON_ENV = "COROBOT_INPUT_JSON"
LIVE_PROMPT_ENV = "COROBOT_PROMPT"
DUMP_IMAGE_DIR_ENV = "COROBOT_DUMP_IMAGE_DIR"
ALLOW_EMPTY_PROMPT_ENV = "COROBOT_ALLOW_EMPTY_PROMPT"
EXPECTED_RGB_PIXELS_ENV = "COROBOT_EXPECT_RGB_PIXELS"

DEFAULT_LIVE_APP_URL = "http://127.0.0.1:8765"
DEFAULT_LIVE_POLICY_HOST = "127.0.0.1"
DEFAULT_LIVE_POLICY_PORT = 8999


def _mock_corobot_input(*, prompt: str = "pick", end_wrench_len: int = 12) -> dict:
    return {
        "observation": {
            "images": {
                "head": np.zeros((4, 5, 3), dtype=np.uint8),
                "hand_left": np.ones((4, 5, 3), dtype=np.uint8),
                "hand_right": np.full((4, 5, 3), 2, dtype=np.uint8),
            },
            "states": {
                "arm_joint_states": list(range(14)),
                "gripper_states": [14, 15],
                "head_joint_states": [16, 17],
                "waist_joint_states": [18, 19],
                "end_wrench_states": list(range(20, 20 + end_wrench_len)),
            },
        },
        "prompt": prompt,
    }


def _unwrap_api_response(response: dict) -> object:
    if "success" in response and not response["success"]:
        raise RuntimeError(response.get("error", "Corobot API returned success=false"))
    return response.get("data", response)


def _read_json_url(url: str) -> object:
    with urllib.request.urlopen(url, timeout=5) as response:
        return _unwrap_api_response(json.loads(response.read().decode("utf-8")))


def _load_msgpack(path: str | pathlib.Path) -> dict:
    return msgpack_numpy.unpackb(pathlib.Path(path).expanduser().read_bytes())


def _load_json(path: str | pathlib.Path) -> dict:
    data = json.loads(pathlib.Path(path).expanduser().read_text())
    return _normalize_std_model_input(_unwrap_api_response(data) if isinstance(data, dict) else data)


def _normalize_std_model_input(data: object, prompt: str | None = None) -> dict:
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dict-like STD_MODEL_INPUT or Observation, got {type(data)}")
    if "observation" in data:
        normalized = dict(data)
        normalized["prompt"] = prompt if prompt is not None else normalized.get("prompt", "")
        return normalized
    if "images" in data and "states" in data:
        return {"observation": data, "prompt": prompt or ""}
    raise ValueError("Data must be a STD_MODEL_INPUT dict or an Observation dict with images/states")


def _load_live_input_from_corobot_app() -> dict:
    app_url = os.environ.get(LIVE_APP_URL_ENV, DEFAULT_LIVE_APP_URL).rstrip("/")
    obs = _read_json_url(f"{app_url}/obs")
    if isinstance(obs, str):
        raise RuntimeError(
            "Corobot /obs returned a string instead of structured JSON. "
            f"Start serve_corobot_policy.py with --debug-dump-dir and set {LIVE_CAPTURE_DIR_ENV}, "
            f"or provide {LIVE_INPUT_MSGPACK_ENV}/{LIVE_INPUT_JSON_ENV}."
        )

    prompt = os.environ.get(LIVE_PROMPT_ENV)
    if prompt is None:
        prompt_response = _read_json_url(f"{app_url}/get_prompt")
        prompt = str(prompt_response) if prompt_response is not None else ""

    return _normalize_std_model_input(obs, prompt=prompt)


def _load_live_corobot_input() -> dict:
    capture_dir = os.environ.get(LIVE_CAPTURE_DIR_ENV)
    if capture_dir:
        request_path = pathlib.Path(capture_dir).expanduser() / "latest_request.msgpack"
        if request_path.exists():
            return _normalize_std_model_input(_load_msgpack(request_path))

    input_msgpack = os.environ.get(LIVE_INPUT_MSGPACK_ENV)
    if input_msgpack:
        return _normalize_std_model_input(_load_msgpack(input_msgpack))

    input_json = os.environ.get(LIVE_INPUT_JSON_ENV)
    if input_json:
        return _load_json(input_json)

    return _load_live_input_from_corobot_app()


def _load_live_action_from_capture() -> dict | None:
    capture_dir = os.environ.get(LIVE_CAPTURE_DIR_ENV)
    if not capture_dir:
        return None
    action_path = pathlib.Path(capture_dir).expanduser() / "latest_action.msgpack"
    if not action_path.exists():
        return None
    return _load_msgpack(action_path)


def _live_enabled() -> bool:
    return os.environ.get(LIVE_TEST_ENV) == "1"


@pytest.fixture(scope="session")
def live_corobot_input() -> dict:
    if not _live_enabled():
        pytest.skip(f"Set {LIVE_TEST_ENV}=1 to run live Corobot step tests.")
    return _load_live_corobot_input()


def _to_hwc_rgb(image: object, camera_name: str) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3:
        raise AssertionError(f"{camera_name} image must be rank-3, got shape {array.shape}")
    if array.shape[-1] == 3:
        hwc = array
    elif array.shape[0] == 3:
        hwc = np.transpose(array, (1, 2, 0))
    else:
        raise AssertionError(f"{camera_name} image must have 3 RGB channels, got shape {array.shape}")

    if not np.issubdtype(hwc.dtype, np.number):
        raise AssertionError(f"{camera_name} image dtype must be numeric, got {hwc.dtype}")

    if np.issubdtype(hwc.dtype, np.integer):
        assert hwc.min() >= 0, f"{camera_name} image has negative pixel values"
        assert hwc.max() <= 255, f"{camera_name} image has pixel values above 255"
    elif np.issubdtype(hwc.dtype, np.floating):
        assert np.isfinite(hwc).all(), f"{camera_name} image has non-finite pixel values"
        assert hwc.min() >= 0.0, f"{camera_name} image has negative pixel values"
        assert hwc.max() <= 255.0, f"{camera_name} image has pixel values above 255"

    return hwc


def _dump_rgb_images(images: dict[str, np.ndarray]) -> None:
    dump_dir = os.environ.get(DUMP_IMAGE_DIR_ENV)
    if not dump_dir:
        return

    from PIL import Image

    output_dir = pathlib.Path(dump_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    for camera_name, image in images.items():
        image_u8 = np.asarray(np.clip(image, 0, 255), dtype=np.uint8)
        Image.fromarray(image_u8, mode="RGB").save(output_dir / f"{camera_name}.png")


def _assert_expected_rgb_pixels(camera_name: str, image: np.ndarray) -> None:
    expected_pixels = os.environ.get(EXPECTED_RGB_PIXELS_ENV)
    if not expected_pixels:
        return

    specs_by_camera = json.loads(expected_pixels)
    camera_specs = specs_by_camera.get(camera_name)
    if camera_specs is None:
        return
    if isinstance(camera_specs, dict):
        camera_specs = [camera_specs]

    for spec in camera_specs:
        x, y = spec["xy"]
        expected = np.asarray(spec["rgb"], dtype=np.float32)
        atol = float(spec.get("atol", 0.0))
        actual = image[y, x].astype(np.float32)
        assert np.allclose(actual, expected, atol=atol), (
            f"{camera_name} RGB pixel mismatch at xy=({x}, {y}): "
            f"actual={actual.tolist()}, expected={expected.tolist()}, atol={atol}"
        )


def _corobot_state_components(data: dict) -> dict[str, np.ndarray]:
    states = data["observation"]["states"]
    return {
        "arm_joint_states": np.asarray(states.get("arm_joint_states") or [], dtype=np.float32).reshape(-1),
        "gripper_states": np.asarray(states.get("gripper_states") or [], dtype=np.float32).reshape(-1),
        "head_joint_states": np.asarray(states.get("head_joint_states") or [], dtype=np.float32).reshape(-1),
        "waist_joint_states": np.asarray(states.get("waist_joint_states") or [], dtype=np.float32).reshape(-1),
        "end_wrench_states": np.asarray(states.get("end_wrench_states") or [], dtype=np.float32).reshape(-1),
    }


def _assert_trajectory(name: str, values: object, expected_dim: int, expected_horizon: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    assert array.shape == (expected_horizon, expected_dim), f"{name} shape mismatch: {array.shape}"
    assert np.isfinite(array).all(), f"{name} contains non-finite values"
    return array


async def _infer_from_live_server(data: dict) -> dict:
    host = os.environ.get(LIVE_POLICY_HOST_ENV, DEFAULT_LIVE_POLICY_HOST)
    port = int(os.environ.get(LIVE_POLICY_PORT_ENV, DEFAULT_LIVE_POLICY_PORT))
    async with _client.connect(f"ws://{host}:{port}", compression=None, max_size=None) as ws:
        metadata = msgpack_numpy.unpackb(await ws.recv())
        assert isinstance(metadata, dict)

        await ws.send(msgpack_numpy.packb(data))
        response = await ws.recv()
        assert not isinstance(response, str), response
        return msgpack_numpy.unpackb(response)


def test_resolve_norm_stats_dir_accepts_file_or_directory(tmp_path):
    norm_dir = tmp_path / "assets"
    norm_file = norm_dir / "norm_stats.json"

    assert serve_corobot_policy.resolve_norm_stats_dir(norm_dir) == norm_dir
    assert serve_corobot_policy.resolve_norm_stats_dir(norm_file) == norm_dir


def test_create_metadata_includes_inference_steps():
    args = serve_corobot_policy.Args(inference_steps=17)

    metadata = serve_corobot_policy.create_metadata(args)

    assert metadata["inference_steps"] == 17


def test_corobot_input_to_openpi_payload_maps_images_prompt_and_truncates_state():
    data = _mock_corobot_input(end_wrench_len=20)

    payload = serve_corobot_policy.corobot_input_to_openpi_payload(data, state_dim=32)

    assert set(payload["images"]) == {"top_head", "hand_left", "hand_right"}
    assert np.array_equal(payload["images"]["top_head"], data["observation"]["images"]["head"])
    assert payload["prompt"] == "pick"
    assert payload["state"].dtype == np.float32
    assert payload["state"].shape == (32,)
    expected_state = np.zeros(32, dtype=np.float32)
    expected_state[:16] = np.arange(16, dtype=np.float32)
    assert np.array_equal(payload["state"], expected_state)


def test_corobot_input_to_openpi_payload_uses_default_prompt_and_pads_state():
    data = _mock_corobot_input(prompt="", end_wrench_len=0)

    payload = serve_corobot_policy.corobot_input_to_openpi_payload(
        data,
        default_prompt="default task",
        state_dim=32,
    )

    assert payload["prompt"] == "default task"
    assert payload["state"].shape == (32,)
    assert np.array_equal(payload["state"][:16], np.arange(16, dtype=np.float32))
    assert np.array_equal(payload["state"][16:], np.zeros(16, dtype=np.float32))


def test_openpi_actions_to_corobot_action_returns_full_chunk_action_dict():
    actions = np.zeros((30, 16), dtype=np.float32)
    actions[:, :14] = np.arange(14, dtype=np.float32)
    actions[:, 14] = -1.0
    actions[:, 15] = 2.0

    action = serve_corobot_policy.openpi_actions_to_corobot_action(
        actions,
        timestamp_ns=123,
    )

    assert action["timestamps"] == 123
    assert action["trajectory_reference_time"] == pytest.approx(0.99)
    assert action["base_link"] == "base_link"
    assert action["left_arm"]["kind"] == "JOINT_ABS"
    assert action["right_arm"]["kind"] == "JOINT_ABS"
    assert len(action["left_arm"]["values"]) == 30
    assert len(action["left_arm"]["values"][0]) == 7
    assert len(action["right_arm"]["values"][0]) == 7
    assert action["left_effector"] == [[0.0]] * 30
    assert np.allclose(action["right_effector"], np.full((30, 1), 2.0 / 120.0))


def test_openpi_actions_to_corobot_action_rejects_short_actions():
    with pytest.raises(ValueError, match="at least 16"):
        serve_corobot_policy.openpi_actions_to_corobot_action(np.zeros((30, 15), dtype=np.float32))


def test_websocket_roundtrip_returns_corobot_action_dict():
    class FakePolicy:
        def __init__(self):
            self.payload = None

        def infer(self, payload):
            self.payload = payload
            actions = np.zeros((2, 16), dtype=np.float32)
            actions[:, 15] = 1.0
            return {"actions": actions, "policy_timing": {"infer_ms": 1.0}}

    async def _roundtrip():
        policy = FakePolicy()
        server = serve_corobot_policy.CorobotPolicyServer(
            policy,
            host="127.0.0.1",
            port=0,
            metadata={"server_type": "test"},
            default_prompt="default task",
        )
        async with _server.serve(
            server.handler,
            "127.0.0.1",
            0,
            compression=None,
            max_size=None,
            process_request=serve_corobot_policy.health_check,
        ) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]
            async with _client.connect(f"ws://127.0.0.1:{port}", compression=None, max_size=None) as ws:
                metadata = msgpack_numpy.unpackb(await ws.recv())
                assert metadata == {"server_type": "test"}

                await ws.send(msgpack_numpy.packb(_mock_corobot_input(prompt="")))
                response = await ws.recv()
                assert not isinstance(response, str)
                action = msgpack_numpy.unpackb(response)

        assert policy.payload["prompt"] == "default task"
        assert policy.payload["state"].shape == (32,)
        assert action["trajectory_reference_time"] == pytest.approx(0.066)
        assert action["left_arm"]["kind"] == "JOINT_ABS"
        assert action["right_arm"]["kind"] == "JOINT_ABS"
        assert action["left_effector"] == [[0.0], [0.0]]
        assert np.allclose(action["right_effector"], np.full((2, 1), 1.0 / 120.0))
        assert set(action) == {
            "timestamps",
            "trajectory_reference_time",
            "base_link",
            "left_arm",
            "right_arm",
            "left_effector",
            "right_effector",
        }

    asyncio.run(_roundtrip())


def test_health_check_returns_ok():
    async def _never_called(_websocket):
        raise AssertionError("health check should not enter websocket handler")

    async def _check():
        async with _server.serve(
            _never_called,
            "127.0.0.1",
            0,
            compression=None,
            max_size=None,
            process_request=serve_corobot_policy.health_check,
        ) as ws_server:
            port = ws_server.sockets[0].getsockname()[1]

            def _read_healthz():
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
                    return response.status, response.read()

            status, body = await asyncio.to_thread(_read_healthz)

        assert status == 200
        assert body == b"OK\n"

    asyncio.run(_check())


@pytest.mark.manual
def test_step1_live_corobot_images_rgb_channels(live_corobot_input):
    payload = serve_corobot_policy.corobot_input_to_openpi_payload(live_corobot_input)
    rgb_images = {}

    for camera_name in ("top_head", "hand_left", "hand_right"):
        image = _to_hwc_rgb(payload["images"][camera_name], camera_name)
        rgb_images[camera_name] = image
        _assert_expected_rgb_pixels(camera_name, image)
        channel_means = image.reshape(-1, 3).mean(axis=0)
        print(f"[step1] {camera_name}: shape={image.shape}, dtype={image.dtype}, rgb_mean={channel_means.tolist()}")

    _dump_rgb_images(rgb_images)


@pytest.mark.manual
def test_step2_live_corobot_state_values_and_shape(live_corobot_input):
    components = _corobot_state_components(live_corobot_input)
    assert components["arm_joint_states"].shape == (14,)
    assert components["gripper_states"].shape == (2,)
    assert components["head_joint_states"].shape == (2,)
    assert components["waist_joint_states"].shape == (2,)

    for name, values in components.items():
        assert np.isfinite(values).all(), f"{name} contains non-finite values"
        print(f"[step2] {name}: shape={values.shape}, values={values.tolist()}")

    payload = serve_corobot_policy.corobot_input_to_openpi_payload(live_corobot_input)
    assert payload["state"].shape == (32,)
    assert np.isfinite(payload["state"]).all()
    print(f"[step2] openpi_state: shape={payload['state'].shape}, values={payload['state'].tolist()}")


@pytest.mark.manual
def test_step3_live_corobot_prompt(live_corobot_input):
    prompt = live_corobot_input.get("prompt", "")
    assert isinstance(prompt, str)
    if os.environ.get(ALLOW_EMPTY_PROMPT_ENV) != "1":
        assert prompt.strip(), f"Prompt is empty. Set {ALLOW_EMPTY_PROMPT_ENV}=1 if this is expected."
    print(f"[step3] prompt={prompt!r}")


@pytest.mark.manual
def test_step4_live_server_action_values_format_and_shape(live_corobot_input):
    action = _load_live_action_from_capture()
    if action is None:
        action = asyncio.run(_infer_from_live_server(live_corobot_input))

    expected_keys = {
        "timestamps",
        "trajectory_reference_time",
        "base_link",
        "left_arm",
        "right_arm",
        "left_effector",
        "right_effector",
    }
    assert set(action) == expected_keys
    assert isinstance(action["timestamps"], int)
    assert action["trajectory_reference_time"] > 0
    assert action["base_link"] == "base_link"
    assert action["left_arm"]["kind"] == "JOINT_ABS"
    assert action["right_arm"]["kind"] == "JOINT_ABS"

    left_arm = np.asarray(action["left_arm"]["values"], dtype=np.float32)
    horizon = left_arm.shape[0]
    assert horizon > 0
    right_arm = _assert_trajectory("right_arm", action["right_arm"]["values"], 7, horizon)
    left_arm = _assert_trajectory("left_arm", action["left_arm"]["values"], 7, horizon)
    left_effector = _assert_trajectory("left_effector", action["left_effector"], 1, horizon)
    right_effector = _assert_trajectory("right_effector", action["right_effector"], 1, horizon)
    assert np.logical_and(left_effector >= 0.0, left_effector <= 1.0).all()
    assert np.logical_and(right_effector >= 0.0, right_effector <= 1.0).all()

    print(f"[step4] horizon={horizon}, trajectory_reference_time={action['trajectory_reference_time']}")
    print(f"[step4] left_arm: shape={left_arm.shape}, min={left_arm.min()}, max={left_arm.max()}")
    print(f"[step4] right_arm: shape={right_arm.shape}, min={right_arm.min()}, max={right_arm.max()}")
    print(f"[step4] left_effector: shape={left_effector.shape}, values={left_effector.reshape(-1).tolist()}")
    print(f"[step4] right_effector: shape={right_effector.shape}, values={right_effector.reshape(-1).tolist()}")
