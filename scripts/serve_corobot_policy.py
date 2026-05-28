import asyncio
import dataclasses
import http
import logging
import pathlib
import time
import traceback
from typing import Any

import numpy as np
from openpi_client import msgpack_numpy
import tyro
import websockets
import websockets.asyncio.server as _server
import websockets.frames

DEFAULT_CONFIG = "pi05_t4_lora_finetune"
# "pi05_t4_1_lora_finetune"  # "pi05_t4_2_lora_finetune" "pi05_t4_lora_finetune"

DEFAULT_CHECKPOINT_DIR = (
    # f"/data/ShishengChen/Lerobot/junsheng/checkpoints/{DEFAULT_CONFIG}/t4_1_lora/8000"
    # f"/data/ShishengChen/Lerobot/junsheng/checkpoints/{DEFAULT_CONFIG}/t4_2_lora/8000"
    f"/data/ShishengChen/Lerobot/junsheng/checkpoints/{DEFAULT_CONFIG}/t4_lora/5000"
)
DEFAULT_NORM_STATS = f"{DEFAULT_CHECKPOINT_DIR}/assets"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8999
DEFAULT_ACTION_DT = 0.033
DEFAULT_STATE_DIM = 32
DEFAULT_INFERENCE_STEPS = 10

DEFAULT_ARM_JOINT_POSITIONS = [
    -0.7776767611503601,
    0.6110292077064514,
    0.0,
    -1.2839710712432861,
    0.7304046154022217,
    1.4953951835632324,
    -0.18760496377944946,
    0.7775720357894897,
    -0.6110292077064514,
    0.0,
    1.284005880355835,
    -0.7304570078849792,
    -1.4953428506851196,
    0.18762239813804626,
]
DEFAULT_GRIPPER_POSITIONS = [0.0, 0.0]
DEFAULT_HEAD_POSITIONS = [0.0, 0.43633230555555524]
DEFAULT_WAIST_POSITIONS = [0.8901176920412174, 0.4598677062988281]

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Args:
    """Serve an OpenPI policy with the websocket protocol expected by Corobot ServicePolicyTask."""

    config: str = DEFAULT_CONFIG
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR
    norm_stats: str = DEFAULT_NORM_STATS
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    default_prompt: str | None = None
    dry_run: bool = False
    action_dt: float = DEFAULT_ACTION_DT
    state_dim: int = DEFAULT_STATE_DIM
    inference_steps: int = DEFAULT_INFERENCE_STEPS
    debug_dump_dir: str | None = None


def resolve_norm_stats_dir(norm_stats: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(norm_stats).expanduser()
    if path.name == "norm_stats.json":
        return path.parent
    return path


def _nested_get(data: dict[str, Any], path: tuple[str, ...], default: Any = None) -> Any:
    current: Any = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _require_nested(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    value = _nested_get(data, path)
    if value is None:
        raise ValueError(f"Missing required field: {'.'.join(path)}")
    return value


def _as_1d_float_array(value: Any) -> np.ndarray:
    if value is None:
        return np.asarray([], dtype=np.float32)
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _fit_state_dim(state: np.ndarray, state_dim: int) -> np.ndarray:
    if state.shape[0] < state_dim:
        return np.pad(state, (0, state_dim - state.shape[0]), constant_values=0.0)
    return state[:state_dim]


def corobot_input_to_openpi_payload(
    data: dict[str, Any],
    *,
    default_prompt: str | None = None,
    state_dim: int = DEFAULT_STATE_DIM,
) -> dict[str, Any]:
    """Convert Corobot STD_MODEL_INPUT dictionaries to the Go1 OpenPI payload."""

    images = {
        "top_head": _require_nested(data, ("observation", "images", "head")),
        "hand_left": _require_nested(data, ("observation", "images", "hand_left")),
        "hand_right": _require_nested(data, ("observation", "images", "hand_right")),
    }

    states_path = ("observation", "states")
    state = np.concatenate(
        [
            _as_1d_float_array(_nested_get(data, (*states_path, "arm_joint_states"))),
            # _as_1d_float_array(_nested_get(data, (*states_path, "gripper_states"))),
            np.clip(_as_1d_float_array(_nested_get(data, (*states_path, "gripper_states"))), 0.0, 120.0) / 120.0,
        ]
    )
    state = _fit_state_dim(state, state_dim)

    prompt = data.get("prompt") or default_prompt or ""

    return {
        "images": images,
        "state": state,
        "prompt": prompt,
    }


def openpi_actions_to_corobot_action(
    actions: np.ndarray,
    *,
    action_dt: float = DEFAULT_ACTION_DT,
    timestamp_ns: int | None = None,
) -> dict[str, Any]:
    """Convert OpenPI action chunks to a Corobot Action-compatible dictionary."""

    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions[np.newaxis, :]
    if actions.ndim != 2:
        raise ValueError(f"Expected actions with rank 2, got shape {actions.shape}")
    if actions.shape[1] < 16:
        raise ValueError(f"Expected at least 16 action dimensions, got shape {actions.shape}")

    action_chunk = actions[:, :16]
    grippers = np.clip(action_chunk[:, 14:16], 0.0, 1.0)
    # grippers = np.clip(action_chunk[:, 14:16], 0.0, 120.0) / 120.0
    timestamp_ns = timestamp_ns if timestamp_ns is not None else int(time.time() * 1e9)

    return {
        "timestamps": int(timestamp_ns),
        "trajectory_reference_time": action_dt * action_chunk.shape[0],
        "base_link": "base_link",
        "left_arm": {"kind": "JOINT_ABS", "values": action_chunk[:, :7].tolist()},
        "right_arm": {"kind": "JOINT_ABS", "values": action_chunk[:, 7:14].tolist()},
        "left_effector": grippers[:, :1].tolist(),
        "right_effector": grippers[:, 1:2].tolist(),
    }


def create_metadata(args: Args) -> dict[str, Any]:
    return {
        "server_type": "corobot_openpi",
        "policy_config": args.config,
        "checkpoint_dir": args.checkpoint_dir,
        "norm_stats": args.norm_stats,
        "action_horizon": 30,
        "action_dim": 16,
        "inference_steps": args.inference_steps,
    }


def create_policy(args: Args):
    if args.inference_steps <= 0:
        raise ValueError(f"inference_steps must be positive, got {args.inference_steps}")

    import jax.numpy as jnp

    import openpi.models.model as _model
    import openpi.policies.policy as _policy
    from openpi.shared import normalize as _normalize
    import openpi.shared.download as _download
    from openpi.training import config as _config
    import openpi.transforms as _transforms

    norm_stats_dir = resolve_norm_stats_dir(args.norm_stats)
    logging.info("Loading norm stats from %s", norm_stats_dir)
    norm_stats = _normalize.load(norm_stats_dir)

    train_config = _config.get_config(args.config)
    checkpoint_dir = _download.maybe_download(str(args.checkpoint_dir))

    logging.info("Loading model config=%s checkpoint=%s", args.config, checkpoint_dir)
    model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    logging.info("Using quantile normalization: %s", data_config.use_quantile_norm)

    return _policy.Policy(
        model,
        transforms=[
            _transforms.InjectDefaultPrompt(args.default_prompt),
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ],
        sample_kwargs={"num_steps": args.inference_steps},
        metadata=train_config.policy_metadata,
    )


class CorobotPolicyServer:
    def __init__(
        self,
        policy: Any,
        *,
        host: str,
        port: int,
        metadata: dict[str, Any],
        default_prompt: str | None = None,
        action_dt: float = DEFAULT_ACTION_DT,
        state_dim: int = DEFAULT_STATE_DIM,
        debug_dump_dir: str | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata
        self._default_prompt = default_prompt
        self._action_dt = action_dt
        self._state_dim = state_dim
        self._debug_dump_dir = pathlib.Path(debug_dump_dir).expanduser() if debug_dump_dir else None
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        async with _server.serve(
            self.handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=health_check,
        ) as server:
            await server.serve_forever()

    async def handler(self, websocket: _server.ServerConnection) -> None:
        logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                request_start = time.monotonic()

                raw_request = await websocket.recv()
                request = msgpack_numpy.unpackb(raw_request)
                receive_done = time.monotonic()

                payload = corobot_input_to_openpi_payload(
                    request,
                    default_prompt=self._default_prompt,
                    state_dim=self._state_dim,
                )

                infer_start = time.monotonic()
                policy_output = self._policy.infer(payload)
                infer_done = time.monotonic()

                action = openpi_actions_to_corobot_action(
                    policy_output["actions"],
                    action_dt=self._action_dt,
                )

                self._dump_debug_artifacts(request, payload, action)

                send_start = time.monotonic()
                packed_action = packer.pack(action)
                await websocket.send(packed_action)
                send_done = time.monotonic()

                receive_ms = (receive_done - request_start) * 1000
                infer_ms = (infer_done - infer_start) * 1000
                send_ms = (send_done - send_start) * 1000
                total_ms = (send_done - request_start) * 1000

                model_infer_ms = None
                policy_timing = policy_output.get("policy_timing")
                if isinstance(policy_timing, dict) and policy_timing.get("infer_ms") is not None:
                    try:
                        model_infer_ms = float(policy_timing["infer_ms"])
                    except (TypeError, ValueError):
                        model_infer_ms = None
                model_timing = f", model_infer={model_infer_ms:.2f}ms" if model_infer_ms is not None else ""

                logger.info(
                    "Served action chunk: total=%.2fms receive=%.2fms inference=%.2fms%s send=%.2fms",
                    total_ms,
                    receive_ms,
                    infer_ms,
                    model_timing,
                    send_ms,
                )

            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    def _dump_debug_artifacts(
        self,
        request: dict[str, Any],
        payload: dict[str, Any],
        action: dict[str, Any],
    ) -> None:
        if self._debug_dump_dir is None:
            return

        try:
            self._debug_dump_dir.mkdir(parents=True, exist_ok=True)
            (self._debug_dump_dir / "latest_request.msgpack").write_bytes(msgpack_numpy.packb(request))
            (self._debug_dump_dir / "latest_payload.msgpack").write_bytes(msgpack_numpy.packb(payload))
            (self._debug_dump_dir / "latest_action.msgpack").write_bytes(msgpack_numpy.packb(action))
        except Exception:
            logger.exception("Failed to write Corobot debug dump")


def health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def main(args: Args) -> None:
    policy = create_policy(args)
    metadata = create_metadata(args)

    if args.dry_run:
        logging.info("Dry run succeeded. Metadata: %s", metadata)
        return

    logging.info("Creating Corobot policy server on %s:%s", args.host, args.port)
    server = CorobotPolicyServer(
        policy,
        host=args.host,
        port=args.port,
        metadata=metadata,
        default_prompt=args.default_prompt,
        action_dt=args.action_dt,
        state_dim=args.state_dim,
        debug_dump_dir=args.debug_dump_dir,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
