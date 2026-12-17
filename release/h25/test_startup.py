"""Offline r3 launcher tests. No Docker, GPUs, weights or model prompts required."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import startup

sys.path.insert(0, str(Path(__file__).resolve().parent / 'snapshot'))
import session14
import transfer18


class Startup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_artifacts_are_private_and_scoped(self):
        manifest = self.root / 'SHA256SUMS'
        manifest.write_bytes(b'one')
        a = startup.cache_paths(self.root, b'580')
        self.assertEqual(a, startup.cache_paths(self.root, b'580'))
        b = startup.cache_paths(self.root, b'581')
        manifest.write_bytes(b'two')
        c = startup.cache_paths(self.root, b'580')
        for k, v in a.items():
            self.assertNotEqual(v, b[k])
            self.assertNotEqual(v, c[k])
            self.assertTrue(Path(v).is_relative_to(self.root))
            self.assertEqual(Path(v).stat().st_mode & 0o077, 0)
        (self.root / 'cache').chmod(0o755)
        with self.assertRaises(PermissionError):
            startup.cache_paths(self.root, b'580')

    def test_visible_devices_only(self):
        buses = ['00000000:83:00.0', '00000000:84:00.0']
        for bus in buses:
            path = self.root / bus[4:]
            path.mkdir()
            (path / 'numa_node').write_text('1')
        self.assertEqual(startup.gpu_node(buses, self.root), 1)
        for node in ('0','-1'):
            (path / 'numa_node').write_text(node)
            self.assertIsNone(startup.gpu_node(buses, self.root))
        self.assertIsNone(startup.gpu_node([], self.root))

    def test_split_physical_cores(self):
        cpus = startup.cpulist('18-35,54-71')
        for cpu in cpus:
            directory = self.root / f'cpu{cpu}/topology'
            directory.mkdir(parents=True)
            base = cpu % 36
            (directory / 'thread_siblings_list').write_text(f'{base},{base+36}')
        groups = startup.rank_cores(cpus, self.root)
        self.assertEqual(groups, '18,19,20,21,22,23,24,25/27,28,29,30,31,32,33,34')
        self.assertIsNone(startup.rank_cores({18,19,54,55}, self.root))

    def test_disabled_and_invalid_topology(self):
        with patch.dict(os.environ, H25_NUMA='off'), patch('os.sched_setaffinity') as pin:
            startup.pin()
            pin.assert_not_called()
        with patch.dict(os.environ, H25_NUMA='-1'):
            with self.assertRaises(ValueError):
                startup.pin()

    def test_warmup_scope_and_apc(self):
        key = self.root / 'key'
        key.write_bytes(os.urandom(32))
        key.chmod(0o600)
        client = Mock()
        def response(cached):
            item = io.BytesIO(json.dumps(dict(
                choices=[dict(finish_reason='length')], usage=dict(
                    prompt_tokens=17400, completion_tokens=48,
                    prompt_tokens_details=dict(cached_tokens=cached)))).encode())
            item.status = 200
            return item
        with patch.object(session14, 'KEY', key), patch.object(transfer18, 'BASE', self.root), \
             patch.dict(os.environ, VLLM_API_KEY='fixture'), \
             patch.object(startup, 'synthetic_request', return_value={'cache_salt':'warm'}), \
             patch.object(startup.http.client, 'HTTPConnection', return_value=client):
            client.getresponse.side_effect = [response(0), response(13824)]
            startup.prime(1234)
            self.assertEqual(client.request.call_count, 2)
            proofs = [c.args[3][session14.HEADER] for c in client.request.call_args_list]
            scopes = [session14.verify(key.read_bytes(), proof, 'Bearer fixture', 'warm', None)
                      for proof in proofs]
            self.assertTrue(scopes[0])
            self.assertEqual(scopes[0], scopes[1])
            client.getresponse.side_effect = [response(0), response(0)]
            with self.assertRaises(RuntimeError):
                startup.prime(1234)
        self.assertEqual(list(self.root.iterdir()), [key])

    def test_ready_after_success_and_always_removed(self):
        marker = self.root / 'ready'
        proc = Mock()
        proc.poll.return_value = None
        def wait(**kwargs):
            self.assertEqual(marker.exists(), 'timeout' not in kwargs)
            proc.poll.return_value = 0
            return 0
        proc.wait.side_effect = wait
        with patch.object(startup, 'READY', marker), patch.object(startup, 'server_up', return_value=True), \
             patch.object(startup, 'prime') as warm:
            warm.side_effect = lambda _: self.assertFalse(marker.exists())
            self.assertEqual(startup.supervise(proc, 1234, True), 0)
            self.assertFalse(marker.exists())
            proc.poll.return_value = None
            self.assertEqual(startup.supervise(proc, 1234, False), 0)
            warm.assert_called_once()
            proc.poll.return_value = None
            warm.side_effect = RuntimeError('warm-up failure')
            with self.assertRaises(RuntimeError):
                startup.supervise(proc, 1234, True)
            proc.terminate.assert_called_once()
            self.assertFalse(marker.exists())


if __name__ == '__main__':
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
