"""Sequential reader for ROS1 bags (format 2.0) that works on a file that is still growing.

Library readers need the index at the end of the file. This reader walks the chunk records from the start,
stops at the first record that is not complete, and keeps a message index (connection, time, offset,
length) that can be extended later from the last complete chunk. Only uncompressed chunks are supported
(the MARS-LVIG bags use none). The bag file is opened read-only and never changed.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

OP_MSG, OP_HEADER, OP_INDEX, OP_CHUNK, OP_CHUNK_INFO, OP_CONN = 0x02, 0x03, 0x04, 0x05, 0x06, 0x07


def _fields(h: bytes) -> dict[str, bytes]:
    out, i = {}, 0
    while i < len(h):
        n = struct.unpack_from('<I', h, i)[0]
        i += 4
        k, v = h[i:i + n].split(b'=', 1)
        out[k.decode()] = v
        i += n
    return out


@dataclass
class Connection:
    conn: int
    topic: str
    type: str
    definition: str = ''


@dataclass
class BagIndex:
    """Message index of the readable part of a bag."""
    path: str
    end: int = 0                                         # file offset after the last complete chunk
    conns: dict[int, Connection] = field(default_factory=dict)
    conn: list = field(default_factory=list)             # per message: connection id
    stamp: list = field(default_factory=list)            # per message: bag time in ns
    offset: list = field(default_factory=list)           # per message: file offset of the data
    length: list = field(default_factory=list)
    index_pos: int = 0                                   # from the bag header: where the index starts
    complete: bool = False

    def arrays(self):
        return (np.asarray(self.conn, np.int32), np.asarray(self.stamp, np.int64),
                np.asarray(self.offset, np.int64), np.asarray(self.length, np.int64))

    def topic_ids(self, topic: str) -> list[int]:
        return [c.conn for c in self.conns.values() if c.topic == topic]

    def messages(self, topic: str):
        """(stamp ns, offset, length) of every indexed message of the topic, in file order."""
        c, s, o, n = self.arrays()
        sel = np.isin(c, self.topic_ids(topic))
        return s[sel], o[sel], n[sel]

    def save(self, path) -> None:
        c, s, o, n = self.arrays()
        conns = np.array([(k, v.topic, v.type) for k, v in self.conns.items()], dtype=object)
        defs = np.array([v.definition for v in self.conns.values()], dtype=object)
        tmp = Path(str(path) + '.tmp.npz')
        np.savez(tmp, conn=c, stamp=s, offset=o, length=n, end=self.end, index_pos=self.index_pos,
                 complete=self.complete, conns=conns, defs=defs, path=self.path)
        tmp.replace(path)

    @classmethod
    def load(cls, path) -> 'BagIndex':
        z = np.load(path, allow_pickle=True)
        idx = cls(path=str(z['path']), end=int(z['end']), index_pos=int(z['index_pos']), complete=bool(z['complete']))
        for (k, topic, typ), d in zip(z['conns'], z['defs']):
            idx.conns[int(k)] = Connection(int(k), str(topic), str(typ), str(d))
        idx.conn, idx.stamp = z['conn'].tolist(), z['stamp'].tolist()
        idx.offset, idx.length = z['offset'].tolist(), z['length'].tolist()
        return idx


def scan(path: str, index: BagIndex | None = None, max_bytes: int | None = None) -> BagIndex:
    """Index the complete chunks of the bag from ``index.end`` (or the start). Safe on a growing file."""
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        if index is None:
            if f.read(13) != b'#ROSBAG V2.0\n':
                raise ValueError('not a ROS bag 2.0')
            hl = struct.unpack('<I', f.read(4))[0]
            hdr = _fields(f.read(hl))
            dl = struct.unpack('<I', f.read(4))[0]
            f.seek(dl, 1)
            index = BagIndex(path=str(path), end=f.tell(), index_pos=struct.unpack('<Q', hdr['index_pos'])[0])
        pos, stop = index.end, size if max_bytes is None else min(size, index.end + max_bytes)
        while pos + 8 <= stop:
            f.seek(pos)
            raw = f.read(4)
            if len(raw) < 4:
                break
            hl = struct.unpack('<I', raw)[0]
            h = f.read(hl)
            dlb = f.read(4)
            if len(h) < hl or len(dlb) < 4:
                break
            dl = struct.unpack('<I', dlb)[0]
            data_at = pos + 8 + hl
            if data_at + dl > size:                      # record not yet complete
                break
            fl = _fields(h)
            op = fl['op'][0]
            if op == OP_CHUNK:
                if fl['compression'] != b'none':
                    raise NotImplementedError(f'chunk compression {fl["compression"]!r}')
                buf = f.read(dl)
                _chunk(buf, data_at, index)
            elif op == OP_CONN:
                _conn(fl, f.read(dl), index)
            elif op == OP_INDEX and pos >= index.index_pos:
                pass
            pos = data_at + dl
            if op in (OP_CHUNK, OP_INDEX, OP_CONN):
                index.end = pos
            if index.index_pos and pos >= index.index_pos:
                index.complete = True
                break
    return index


def _conn(fl: dict, data: bytes, index: BagIndex) -> None:
    cid = struct.unpack('<I', fl['conn'])[0]
    if cid in index.conns:
        return
    d = _fields(data)
    index.conns[cid] = Connection(cid, fl['topic'].decode(), d.get('type', b'').decode(),
                                  d.get('message_definition', b'').decode(errors='replace'))


def _chunk(buf: bytes, base: int, index: BagIndex) -> None:
    i = 0
    while i + 8 <= len(buf):
        hl = struct.unpack_from('<I', buf, i)[0]
        fl = _fields(buf[i + 4:i + 4 + hl])
        dl = struct.unpack_from('<I', buf, i + 4 + hl)[0]
        at = i + 8 + hl
        op = fl['op'][0]
        if op == OP_MSG:
            sec, nsec = struct.unpack('<II', fl['time'])
            index.conn.append(struct.unpack('<I', fl['conn'])[0])
            index.stamp.append(sec * 1_000_000_000 + nsec)
            index.offset.append(base + at)
            index.length.append(dl)
        elif op == OP_CONN:
            _conn(fl, buf[at:at + dl], index)
        i = at + dl


def read(path: str, offset: int, length: int) -> bytes:
    with open(path, 'rb') as f:
        f.seek(offset)
        return f.read(length)


# ---- message decoders (ROS1 serialisation, little endian) ------------------------------------------------
class _Buf:
    def __init__(self, b: bytes):
        self.b, self.i = b, 0

    def u32(self):
        v = struct.unpack_from('<I', self.b, self.i)[0]
        self.i += 4
        return v

    def take(self, fmt):
        v = struct.unpack_from('<' + fmt, self.b, self.i)
        self.i += struct.calcsize('<' + fmt)
        return v

    def string(self):
        n = self.u32()
        s = self.b[self.i:self.i + n]
        self.i += n
        return s

    def header(self):
        seq, sec, nsec = self.take('III')
        frame = self.string().decode()
        return dict(seq=seq, stamp=sec + nsec * 1e-9, frame_id=frame)


def compressed_image(b: bytes) -> dict:
    r = _Buf(b)
    h = r.header()
    fmt = r.string().decode()
    data = r.string()
    return dict(header=h, format=fmt, data=data)


def navsatfix(b: bytes) -> dict:
    r = _Buf(b)
    h = r.header()
    status, service = r.take('bH')
    lat, lon, alt = r.take('ddd')
    cov = np.array(r.take('9d')).reshape(3, 3)
    ctype = r.take('B')[0]
    return dict(header=h, status=status, lat=lat, lon=lon, alt=alt, cov=cov, cov_type=ctype)


def quaternion_stamped(b: bytes) -> dict:
    r = _Buf(b)
    h = r.header()
    x, y, z, w = r.take('dddd')
    return dict(header=h, q=np.array([x, y, z, w]))


def imu(b: bytes) -> dict:
    r = _Buf(b)
    h = r.header()
    q = np.array(r.take('dddd'))
    r.take('9d')
    w = np.array(r.take('ddd'))
    r.take('9d')
    a = np.array(r.take('ddd'))
    return dict(header=h, q=q, gyro=w, acc=a)


def vector3_stamped(b: bytes) -> dict:
    r = _Buf(b)
    h = r.header()
    return dict(header=h, v=np.array(r.take('ddd')))


def float32_stamped(b: bytes) -> dict:
    r = _Buf(b)
    return dict(value=r.take('f')[0])


DATASETS = '/home/leonard/git/ellipse-recog/data/datasets'
DOWNLOAD = '/home/leonard/Downloads/Unconfirmed 338258.crdownload'


def find_bag() -> str:
    """The AMtown bag: under data/datasets (name with 'amtown' in any spelling), else in Downloads (complete,
    then still downloading). Read only."""
    import glob
    for root in (DATASETS, os.path.dirname(DOWNLOAD)):
        for p in sorted(glob.glob(f'{root}/**/*', recursive=True)):
            if 'amtown' in os.path.basename(p).lower() and p.lower().endswith('.bag'):
                return p
    return DOWNLOAD


def default_index_path(bag_path: str) -> Path:
    work = Path(os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work'))
    return work / 'demos' / 'aerial' / 'bag_index.npz'
