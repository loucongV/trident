#!/usr/bin/env python3
"""使用官方 tritonclient[grpc]==2.59.0 验证 trident 协议兼容性。"""

import argparse
import concurrent.futures
import sys

import numpy as np
import tritonclient.grpc as grpcclient
from tritonclient.utils import np_to_triton_dtype


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="127.0.0.1:8001", help="gRPC 推理服务地址")
    parser.add_argument("--model", default="aigc_maxvit", help="测试模型名称")
    parser.add_argument("--shape", default="1,3,512,512", help="输入张量 shape")
    parser.add_argument("--concurrency", type=int, default=4, help="并发请求数")
    args = parser.parse_args()

    shape = tuple(int(x) for x in args.shape.split(","))
    client = grpcclient.InferenceServerClient(url=args.url)

    assert client.is_server_live(), "ServerLive 返回 False"
    assert client.is_server_ready(), "ServerReady 返回 False"
    assert client.is_model_ready(args.model), f"ModelReady({args.model}) 返回 False"

    server_meta = client.get_server_metadata()
    model_meta = client.get_model_metadata(args.model)
    model_cfg = client.get_model_config(args.model)
    print(f"[OK] server={server_meta.name} v{server_meta.version}")
    print(f"[OK] model={model_meta.name} versions={list(model_meta.versions)} max_batch={model_cfg.config.max_batch_size}")

    input_name = model_meta.inputs[0].name
    output_names = [o.name for o in model_meta.outputs]

    def run_once(idx: int):
        arr = np.full(shape, float(idx + 1), dtype=np.float32)
        inp = grpcclient.InferInput(input_name, arr.shape, np_to_triton_dtype(arr.dtype))
        inp.set_data_from_numpy(arr)
        outs = [grpcclient.InferRequestedOutput(name) for name in output_names]
        resp = client.infer(model_name=args.model, inputs=[inp], outputs=outs, request_id=f"py-{idx}")
        return {name: resp.as_numpy(name) for name in output_names}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(run_once, i) for i in range(args.concurrency)]
        for i, fut in enumerate(futs):
            res = fut.result()
            shapes = {k: (v.shape, str(v.dtype)) for k, v in res.items()}
            print(f"[OK] req#{i} outputs={shapes}")

    client.close()
    print("ALL TRITONCLIENT CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
