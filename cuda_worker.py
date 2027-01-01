import argparse
import contextlib
import os
import pickle
import socket
import struct
import sys
from pathlib import Path

from cuda_inference import MAX_MESSAGE_BYTES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--device", type=int)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ipc-port", type=int)
    args = parser.parse_args()
    if not args.check and (args.model is None or args.device is None):
        parser.error("--model und --device sind erforderlich")

    dll_directory_handles = []
    if getattr(sys, "frozen", False):
        dll_directory = Path(sys._MEIPASS) / "cuda_dlls"
        if dll_directory.is_dir():
            dll_directory_handles.append(os.add_dll_directory(str(dll_directory)))

    connection = None
    if args.ipc_port is not None:
        connection = socket.create_connection(("127.0.0.1", args.ipc_port), timeout=10)
        connection.settimeout(None)
        connection.sendall(bytes.fromhex(os.environ.pop("PTZ_CUDA_IPC_TOKEN")))
        input_stream = connection.makefile("rb")
    else:
        input_stream = sys.stdin.buffer
    output = sys.stdout.buffer

    def reply(value):
        if connection is None:
            pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)
            output.flush()
        else:
            payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            connection.sendall(struct.pack("!Q", len(payload)) + payload)

    if args.check:
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider fehlt im CUDA-Worker")
        print("CUDAExecutionProvider verfügbar")
        return 0

    try:
        with contextlib.redirect_stdout(sys.stderr):
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                directory = str(dll_directory) if getattr(sys, "frozen", False) else None
                ort.preload_dlls(directory=directory)
            session = ort.InferenceSession(
                args.model,
                providers=[
                    ("CUDAExecutionProvider", {"device_id": args.device}),
                    "CPUExecutionProvider",
                ],
            )
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError("CUDAExecutionProvider konnte nicht aktiviert werden")
        input_name = session.get_inputs()[0].name
        output_names = [item.name for item in session.get_outputs()]
        reply({"outputs": output_names})
    except Exception as exc:
        reply({"error": str(exc)})
        return 1

    while True:
        try:
            if connection is None:
                request = pickle.load(input_stream)
            else:
                header = input_stream.read(8)
                if not header:
                    return 0
                if len(header) != 8:
                    raise EOFError
                size = struct.unpack("!Q", header)[0]
                if size > MAX_MESSAGE_BYTES:
                    raise ValueError("CUDA-Eingabe überschreitet die maximale Größe")
                payload = input_stream.read(size)
                if len(payload) != size:
                    raise EOFError
                request = pickle.loads(payload)
        except EOFError:
            return 0
        try:
            outputs = session.run(request["outputs"], {input_name: request["input"]})
            reply({"outputs": outputs})
        except Exception as exc:
            reply({"error": str(exc)})


if __name__ == "__main__":
    raise SystemExit(main())
