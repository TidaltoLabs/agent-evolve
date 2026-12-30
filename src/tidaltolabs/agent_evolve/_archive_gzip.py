"""严格单成员 gzip 流式解压包装器（供 CheckpointArchiver 防尾随 NUL 与多成员拼接）。"""

from __future__ import annotations

import io
import zlib
from collections.abc import Callable
from typing import Any, BinaryIO

_MAX_ZERO_OUTPUT_TRAILER_BYTES = 65536


class StrictSingleGzipStream(io.RawIOBase):
    """基于 `zlib.decompressobj` 的严格单成员 gzip 解压器（拒绝截断、尾随数据与拼接成员）。"""

    def __init__(
        self,
        inner: BinaryIO,
        *,
        max_bytes: int,
        error_factory: Callable[[str], Exception],
    ) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self._error_factory = error_factory
        self._decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self._buf = bytearray()
        self._total_out = 0
        self._last_nonzero_end = 0
        self._zero_out_trailer_bytes = 0
        self._eof = False

    @property
    def total_out(self) -> int:
        """返回已解压输出的累计字节数。"""
        return self._total_out

    @property
    def last_nonzero_end(self) -> int:
        """返回已解压输出中最后一个非零字节的末尾偏移（开区间）。"""
        return self._last_nonzero_end

    def readable(self) -> bool:
        return True

    def _feed_until(self, target_len: int) -> None:
        while not self._eof and len(self._buf) < target_len:
            remaining_cap = self._max_bytes - self._total_out
            if self._decomp.unconsumed_tail:
                src = self._decomp.unconsumed_tail
            else:
                src = self._inner.read(32768)
            if not src:
                if not self._decomp.eof:
                    raise self._error_factory("gzip 归档流截断或缺少合法 trailer。")
                self._finalize_eof()
                return
            out = self._decomp.decompress(src, max_length=max(remaining_cap, 0) + 1)
            prev_out = self._total_out
            self._total_out += len(out)
            if self._total_out > self._max_bytes:
                raise self._error_factory(
                    f"归档解压流总字节数超过上限 ({self._max_bytes})，疑似压缩炸弹。"
                )
            if out:
                stripped = out.rstrip(b"\x00")
                if stripped:
                    self._last_nonzero_end = prev_out + len(stripped)
                self._buf.extend(out)
            consumed_len = max(
                len(src) - len(self._decomp.unconsumed_tail) - len(self._decomp.unused_data),
                0,
            )
            if remaining_cap <= 0:
                # 恰好达到 max_bytes 后可能仍需消费 unconsumed_tail 或多轮读取被 chunk 拆分的 8B gzip trailer；
                # 按实际已消费字节（含首达上限时的 unconsumed_tail）在 eof 前累计，防止 BytesIO 漏计与无限空块 DoS
                if consumed_len == 0 and not out and not self._decomp.eof:
                    raise self._error_factory(
                        f"归档解压流总字节数达到上限 ({self._max_bytes}) 后无法继续推进，疑似损坏。"
                    )
                self._zero_out_trailer_bytes += consumed_len
            elif self._total_out == self._max_bytes and not self._decomp.eof:
                # zlib 可能在首次达到 max_bytes 的同一读块内直接吞入零输出块（不留在 unconsumed_tail），
                # 故补记该块扣除实际产出后的净余消费字节，确保 BytesIO 与逐字节流上限一致
                self._zero_out_trailer_bytes += max(consumed_len - len(out), 0)
            if self._zero_out_trailer_bytes > _MAX_ZERO_OUTPUT_TRAILER_BYTES:
                raise self._error_factory(
                    f"归档解压流总字节数达到上限 ({self._max_bytes}) 后仍未结束，疑似异常膨胀或损坏。"
                )
            if self._decomp.eof:
                self._finalize_eof()
                return

    def _finalize_eof(self) -> None:
        self._eof = True
        if self._decomp.unused_data:
            raise self._error_factory("归档存在尾随数据或拼接多成员 gzip，已拒绝。")
        trailing = self._inner.read(1)
        if trailing:
            raise self._error_factory("归档存在尾随数据或拼接多成员 gzip，已拒绝。")

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        want = 65536 if (size is None or size < 0) else size
        if len(self._buf) < want and not self._eof:
            self._feed_until(want)
        if not self._buf:
            return b""
        if size is None or size < 0:
            data = bytes(self._buf)
            self._buf.clear()
            return data
        data = bytes(self._buf[:size])
        del self._buf[:size]
        return data

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


__all__ = ["StrictSingleGzipStream"]
