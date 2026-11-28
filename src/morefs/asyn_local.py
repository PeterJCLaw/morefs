import shutil
import sys
from asyncio import get_running_loop, iscoroutinefunction
from collections.abc import Awaitable
from functools import partial, wraps
from typing import Callable, TypeVar

import aiofile
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.local import LocalFileSystem

if sys.version_info < (3, 10):  # pragma: no cover
    from typing_extensions import ParamSpec
else:  # pragma: no cover
    from typing import ParamSpec

P = ParamSpec("P")
R = TypeVar("R")


def wrap(func: Callable[P, R]) -> Callable[P, Awaitable[R]]:
    @wraps(func)
    async def run(*args: P.args, **kwargs: P.kwargs) -> R:
        loop = get_running_loop()
        pfunc = partial(func, *args, **kwargs)
        return await loop.run_in_executor(None, pfunc)

    return run


class AsyncLocalFileSystem(AsyncFileSystem, LocalFileSystem):
    """Async implementation of LocalFileSystem.

    This filesystem provides both async and sync methods. The sync methods are not
    overridden and use LocalFileSystem's implementation.

    The async methods run the respective sync methods in a threadpool executor.
    It also provides open_async() method that supports asynchronous file operations,
    using `aiofile`_.

    Note that some async methods like _find may call these wrapped async methods
    many times, and might have high overhead.
    In that case, it might be faster to run the whole operation in a threadpool,
    which is available as `_*_async()` versions of the API.
    eg: _find_async()/_get_file_async, etc.

    .. aiofile:
        https://github.com/mosquito/aiofile
    """

    mirror_sync_methods = False

    _chmod = wrap(LocalFileSystem.chmod)
    _cp_file = wrap(LocalFileSystem.cp_file)
    _created = wrap(LocalFileSystem.created)
    _find_async = wrap(LocalFileSystem.find)
    _get_file_async = wrap(LocalFileSystem.get_file)
    _info = wrap(LocalFileSystem.info)
    _islink = wrap(LocalFileSystem.islink)
    _lexists = wrap(LocalFileSystem.lexists)
    _link = wrap(LocalFileSystem.link)
    _ls = wrap(LocalFileSystem.ls)
    _makedirs = wrap(LocalFileSystem.makedirs)
    _mkdir = wrap(LocalFileSystem.mkdir)
    _modified = wrap(LocalFileSystem.modified)

    # `mv_file` was renamed to `mv` in fsspec==2024.5.0
    # https://github.com/fsspec/filesystem_spec/pull/1585
    _mv = wrap(getattr(LocalFileSystem, "mv", None) or LocalFileSystem.mv_file)  # type: ignore[call-overload]
    _mv_file = _mv
    _put_file = wrap(LocalFileSystem.put_file)
    _rm = wrap(LocalFileSystem.rm)
    _rm_file = wrap(LocalFileSystem.rm_file)
    _rmdir = wrap(LocalFileSystem.rmdir)
    _touch = wrap(LocalFileSystem.touch)
    _symlink = wrap(LocalFileSystem.symlink)
    sign = LocalFileSystem.sign

    async def _read_text(
        self,
        path,
        encoding="utf-8",
        # errors=None,
        # newline=None,
        **kwargs,
    ):
        """Get the contents of the file as a string.

        Parameters
        ----------
        path: str
            URL of file on this filesystems
        encoding: same as `open`

        Note: `errors` and `newline` are not yet supported by `aiofile`.
        """
        async with await self.open_async(
            path,
            mode="r",
            encoding=encoding,
            # errors=errors,
            # newline=newline,
            **kwargs,
        ) as f:
            return await f.read()

    async def _write_text(
        self,
        path,
        value,
        encoding="utf-8",
        # errors=None,
        # newline=None,
        **kwargs,
    ):
        """Write the text to the given file.

        An existing file will be overwritten.

        Parameters
        ----------
        path: str
            URL of file on this filesystems
        value: str
            Text to write.
        encoding: same as `open`

        Note: `errors` and `newline` are not yet supported by `aiofile`.
        """
        async with await self.open_async(
            path,
            mode="w",
            encoding=encoding,
            # errors=errors,
            # newline=newline,
            **kwargs,
        ) as f:
            return await f.write(value)

    async def _cat_file(self, path, start=None, end=None, **kwargs):
        """Get the content of a file

        Parameters
        ----------
        path: URL of file on this filesystems
        start, end: int
            Bytes limits of the read. If negative, backwards from end,
            like usual python slices. Either can be None for start or
            end of file, respectively
        kwargs: passed to ``open()``.
        """
        # explicitly set buffering off?
        async with await self.open_async(path, "rb", **kwargs) as f:
            if start is not None:
                if start >= 0:
                    await f.seek(start)
                else:
                    await f.seek(max(0, f.size + start))
            if end is not None:
                if end < 0:
                    end = f.size + end
                return await f.read(end - await f.tell())
            return await f.read()

    async def _pipe_file(self, path, value, mode="overwrite", **kwargs):
        """Set the bytes of given file"""
        mode = "xb" if mode == "create" else "wb"
        async with await self.open_async(path, mode=mode, **kwargs) as f:
            await f.write(value)

    async def _get_file(self, src, dst, **kwargs):  # pylint: disable=arguments-renamed
        if not iscoroutinefunction(getattr(dst, "write", None)):
            src = self._strip_protocol(src)
            return await self._get_file_async(src, dst)

        fsrc = await self.open_async(src, "rb")
        async with fsrc:
            while True:
                buf = await fsrc.read(length=shutil.COPY_BUFSIZE)
                if not buf:
                    break
                await dst.write(buf)

    async def open_async(self, path, mode="rb", **kwargs):
        path = self._strip_protocol(path)
        if self.auto_mkdir and "w" in mode:
            await self._makedirs(self._parent(path), exist_ok=True)
        return await aiofile.async_open(path, mode, **kwargs)

    # ------------------------------------------------------------------------
    # Aliases

    async def _read_bytes(self, path, start=None, end=None, **kwargs):
        """Alias of `AsyncLocalFileSystem._cat_file`."""
        return await self._cat_file(path, start=start, end=end, **kwargs)

    async def _write_bytes(self, path, value, **kwargs):
        """Alias of `AsyncLocalFileSystem._pipe_file`."""
        return await self._pipe_file(path, value, **kwargs)
