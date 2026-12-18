"""Exact packing tests for signed subnormals, normals and rejected inputs."""

import torch
from decode.compact import cpu_half, pack, expand


def test_roundtrip():
    for device in (0, 1):
        # Exercise every half subnormal, and every normal used by the codec.
        small = torch.arange(1024)
        normal = torch.arange(1024, (4096 - 896) * 8, 8)
        pattern = torch.cat((small, normal))
        words = torch.cat((pattern, pattern + 32768)).short().view(8, -1)
        x = words.view(torch.half).to(device)
        coded = pack(x)
        assert torch.equal(cpu_half(coded).view(torch.int16), words)
        assert torch.equal(expand(coded).cpu().view(torch.int16), words)
        assert coded.numel() * 16 == x.numel() * 13
        for bad in (1025, 25600, 31744, 32767):
            invalid = x.clone()
            invalid.view(torch.int16)[0, 0] = bad
            try:
                pack(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("unrepresentable input was accepted")
    print("lossless dense storage OK", flush=True)


if __name__ == "__main__":
    test_roundtrip()
