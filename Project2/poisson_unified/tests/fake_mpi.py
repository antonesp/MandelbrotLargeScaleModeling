"""TEST-ONLY in-process MPI simulator, never imported by production code.

It exercises the actual solver's collective ordering, face datatypes and halo
routing across Python threads. This is NOT a real MPI transport or a timing
validation; real multi-process tests live in validate_mpi.py.
"""
from __future__ import annotations
import copy
import itertools
import math
import socket
import threading
import types
import numpy as np

PROC_NULL = -2


class Group:
    def __init__(self, size):
        self.size = size
        self.condition = threading.Condition()
        self.collectives = {}
        self.messages = {}
        self.receives = {}

    def collective(self, index, kind, rank, value, op=None):
        with self.condition:
            state = self.collectives.setdefault(index, {'kind': kind, 'values': {}, 'readers': 0})
            if state['kind'] != kind:
                raise AssertionError(f'Collective order mismatch: {kind} vs {state["kind"]}')
            state['values'][rank] = copy.deepcopy(value)
            if len(state['values']) == self.size:
                values = [state['values'][r] for r in range(self.size)]
                if kind in ('allreduce', 'Allreduce'):
                    if op == 'sum':
                        result = sum(values)
                    elif op == 'max':
                        result = np.maximum.reduce(values) if isinstance(values[0], np.ndarray) else max(values)
                    elif op == 'min':
                        result = np.minimum.reduce(values) if isinstance(values[0], np.ndarray) else min(values)
                    else:
                        raise AssertionError(f'Unknown reduction: {op}')
                elif kind in ('gather', 'allgather'):
                    result = values
                elif kind in ('Dup', 'Create_cart'):
                    result = Group(self.size)
                else:
                    result = None
                state['result'] = result
                self.condition.notify_all()
            ready = self.condition.wait_for(lambda: 'result' in state, timeout=30)
            if not ready:
                raise TimeoutError(f'Simulated collective {index} ({kind}) timed out')
            result = state['result']
            if kind not in ('Dup', 'Create_cart'):
                result = copy.deepcopy(result)
            state['readers'] += 1
            if state['readers'] == self.size:
                del self.collectives[index]
            return result

    def send(self, key, values):
        with self.condition:
            requests = self.receives.get(key)
            if requests:
                request = requests.pop(0)
                request.deliver(values)
            else:
                self.messages.setdefault(key, []).append(values.copy())

    def receive(self, key, request):
        with self.condition:
            messages = self.messages.get(key)
            if messages:
                request.deliver(messages.pop(0))
            else:
                self.receives.setdefault(key, []).append(request)


class Request:
    def __init__(self, array=None, datatype=None):
        self.array = array
        self.datatype = datatype
        self.event = threading.Event()
        if array is None:
            self.event.set()

    def deliver(self, values):
        target = self.array[self.datatype.selection]
        if target.shape != values.shape:
            raise AssertionError(f'Message extent mismatch {target.shape} vs {values.shape}')
        target[...] = values
        self.event.set()

    def Wait(self):
        if not self.event.wait(30):
            raise TimeoutError('Simulated receive timed out')

    @staticmethod
    def Waitall(requests):
        for request in requests:
            request.Wait()


class Datatype:
    def __init__(self, shape=None, subsizes=None, starts=None):
        self.shape = shape
        self.selection = None if starts is None else tuple(slice(s, s+n) for s, n in zip(starts, subsizes))
        self.freed = False

    def Create_subarray(self, shape, subsizes, starts, order=None):
        return Datatype(shape, subsizes, starts)

    def Commit(self):
        return None

    def Free(self):
        self.freed = True


class Comm:
    def __init__(self, group, rank, dims=None):
        self.group = group
        self.rank = rank
        self.dims = dims
        self.sequence = 0

    def _collective(self, kind, value=None, op=None):
        index = self.sequence
        self.sequence += 1
        return self.group.collective(index, kind, self.rank, value, op)

    def Get_size(self):
        return self.group.size

    def Get_rank(self):
        return self.rank

    def Barrier(self):
        self._collective('Barrier')

    def Dup(self):
        return Comm(self._collective('Dup'), self.rank)

    Clone = Dup

    def Create_cart(self, dims, periods, reorder=False):
        assert math.prod(dims) == self.Get_size()
        assert not any(periods) and not reorder
        return Comm(self._collective('Create_cart'), self.rank, tuple(dims))

    def Get_coords(self, rank):
        return tuple(int(c) for c in np.unravel_index(rank, self.dims))

    def Shift(self, axis, distance):
        coords = list(self.Get_coords(self.rank))
        neighbors = []
        for offset in (-distance, distance):
            neighbor = coords.copy()
            neighbor[axis] += offset
            if not 0 <= neighbor[axis] < self.dims[axis]:
                neighbors.append(PROC_NULL)
            else:
                neighbors.append(int(np.ravel_multi_index(tuple(neighbor), self.dims)))
        return tuple(neighbors)

    def allreduce(self, value, op):
        return self._collective('allreduce', value, op)

    def Allreduce(self, sendbuf, recvbuf, op):
        recvbuf[...] = self._collective('Allreduce', np.asarray(sendbuf).copy(), op)

    def allgather(self, value):
        return self._collective('allgather', value)

    def gather(self, value, root=0):
        values = self._collective('gather', value)
        return values if self.rank == root else None

    def Irecv(self, spec, source, tag):
        request = Request(spec[0], spec[2])
        self.group.receive((source, self.rank, tag), request)
        return request

    def Isend(self, spec, dest, tag):
        assert not spec[2].freed
        values = spec[0][spec[2].selection].copy()
        self.group.send((self.rank, dest, tag), values)
        return Request()

    def Free(self):
        pass

    def Abort(self, status):
        raise RuntimeError(f'Simulated MPI abort: {status}')


def compute_dims(ranks, ndims):
    n = ndims if isinstance(ndims, int) else len(ndims)
    factors, remaining = [], ranks
    divisor = 2
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
        divisor += 1
    if remaining > 1:
        factors.append(remaining)
    dims = [1] * n
    for factor in sorted(factors, reverse=True):
        dims[dims.index(min(dims))] *= factor
    return sorted(dims, reverse=True)


def make_module():
    module = types.ModuleType('mpi4py')
    module.MPI = types.SimpleNamespace(
        COMM_WORLD=Comm(Group(1), 0), Compute_dims=compute_dims,
        PROC_NULL=PROC_NULL, ORDER_C='C', MAX='max', MIN='min', SUM='sum',
        DOUBLE=Datatype(), Request=Request, Get_processor_name=lambda: socket.gethostname(),
        Get_library_version=lambda: 'TEST-ONLY in-process MPI simulator (not real MPI)',
    )
    return module
