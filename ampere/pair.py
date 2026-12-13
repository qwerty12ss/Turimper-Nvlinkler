"""Verify the CUDA-visible pair, even when container ordinals differ from NVML."""
import pynvml as nv
import torch


def check():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select exactly two devices with GPUS or CUDA_VISIBLE_DEVICES")
    nv.nvmlInit()
    try:
        cards = []
        for i in range(2):
            prop = torch.cuda.get_device_properties(i)
            if (prop.major, prop.minor) != (8, 6) or "RTX 3090" not in prop.name:
                raise RuntimeError(f"Device {i} is {prop.name}, expected RTX 3090")
            if not torch.cuda.can_device_access_peer(i, 1-i):
                raise RuntimeError(f"CUDA peer access failed from device {i}")
            uuid = str(prop.uuid).removeprefix("GPU-")
            cards.append(nv.nvmlDeviceGetHandleByUUID("GPU-" + uuid))
        buses = [nv.nvmlDeviceGetPciInfo(card).busId for card in cards]
        for i, card in enumerate(cards):
            if not nv.nvmlDeviceGetNvLinkState(card, 0) or (
                nv.nvmlDeviceGetNvLinkRemotePciInfo(card, 0).busId != buses[1-i]
            ):
                raise RuntimeError(f"Missing NVLink bridge between {buses}")
        print("RTX 3090 TP2, bidirectional P2P and NVLink OK", flush=True)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    check()
