"""Unit tests for core.logger module."""

import unittest
import sys
import io
import os
import pickle
import traceback
import multiprocessing
from contextlib import contextmanager, redirect_stdout
from quickstats.core.logger import (
    TextColors,
    Verbosity,
    Logger,
    ContextLoggerWrapper,
    switch_verbosity,
    set_default_log_format,
    set_verbosity,
    _LOGGER_
)
from quickstats.core.mixins import LoggingMixin

@contextmanager
def captured_output():
    """Context manager to capture stdout."""
    new_out = io.StringIO()
    old_out = sys.stdout
    try:
        sys.stdout = new_out
        yield new_out
    finally:
        sys.stdout = old_out

class TestTextColors(unittest.TestCase):
    """Test TextColors class functionality."""

    def test_colorize(self):
        """Test text colorization."""
        colored = TextColors.colorize("test", "red")
        self.assertIn("test", colored)
        self.assertIn(TextColors.CODES["red"], colored)
        self.assertIn(TextColors.CODES["reset"], colored)

    def test_invalid_color(self):
        """Test handling of invalid colors."""
        self.assertEqual(TextColors.colorize("test", None), "test")
        self.assertEqual(TextColors.colorize("test", "invalid"), "test")

    def test_format_comparison(self):
        """Test text comparison formatting."""
        left, right = TextColors.format_comparison(
            "abc", "abd",
            equal_color="blue",
            delete_color="red",
            insert_color="green"
        )
        self.assertIn(TextColors.CODES["blue"], left)
        self.assertIn(TextColors.CODES["red"], left)
        self.assertIn(TextColors.CODES["blue"], right)
        self.assertIn(TextColors.CODES["green"], right)

class TestVerbosity(unittest.TestCase):
    """Test Verbosity enum functionality."""

    def test_ordering(self):
        """Test verbosity level ordering."""
        self.assertLess(Verbosity.DEBUG, Verbosity.INFO)
        self.assertLess(Verbosity.INFO, Verbosity.WARNING)
        self.assertLess(Verbosity.WARNING, Verbosity.ERROR)
        self.assertLess(Verbosity.ERROR, Verbosity.CRITICAL)

    def test_comparison(self):
        """Test verbosity comparison with different types."""
        self.assertLess(Verbosity.DEBUG, 20)  # INFO level
        self.assertLess(Verbosity.DEBUG, "INFO")
        self.assertEqual(Verbosity.INFO, "INFO")
        self.assertEqual(Verbosity.INFO, 20)

class TestLogger(unittest.TestCase):
    """Test Logger class functionality."""

    def setUp(self):
        self.printer = Logger(
            verbosity=Verbosity.INFO,
            fmt="basic",
            name="test"
        )

    def test_verbosity_setting(self):
        """Test verbosity level setting and parsing."""
        self.printer.verbosity = "DEBUG"
        self.assertEqual(self.printer.verbosity, Verbosity.DEBUG)
        self.printer.verbosity = Verbosity.INFO
        self.assertEqual(self.printer.verbosity, Verbosity.INFO)
        self.printer.verbosity = 30  # WARNING
        self.assertEqual(self.printer.verbosity, Verbosity.WARNING)

    def test_basic_output(self):
        """Test basic message output."""
        with captured_output() as out:
            self.printer.info("test message")
            output = out.getvalue()
            self.assertIn("[INFO]", output)
            self.assertIn("test message", output)

    def test_format_switching(self):
        """Test format switching."""
        self.printer.set_format("detailed")
        with captured_output() as out:
            self.printer.info("test")
            detailed = out.getvalue()
            self.assertIn("PID:", detailed)
            self.assertIn("TID:", detailed)

        self.printer.set_format("basic")
        with captured_output() as out:
            self.printer.info("test")
            basic = out.getvalue()
            self.assertNotIn("PID:", basic)
            self.assertNotIn("TID:", basic)

    def test_time_formatting(self):
        """Test time format customization."""
        self.printer.set_format("detailed")
        self.printer.set_timefmt(datefmt="%H:%M:%S")

        with captured_output() as out:
            self.printer.info("test")
            output = out.getvalue()
            # Check time format (HH:MM:SS.mmm)
            self.assertRegex(output, r"\d{2}:\d{2}:\d{2}\.\d{3}")

    def test_verbosity_filtering(self):
        """Test message filtering by verbosity."""
        self.printer.verbosity = Verbosity.WARNING
        with captured_output() as out:
            self.printer.debug("debug")  # Should not print
            self.printer.info("info")    # Should not print
            self.printer.warning("warn") # Should print
            self.printer.error("error")  # Should print

            output = out.getvalue()
            self.assertNotIn("debug", output)
            self.assertNotIn("info", output)
            self.assertIn("warn", output)
            self.assertIn("error", output)

    def test_bare_output(self):
        """Test bare (unformatted) output."""
        with captured_output() as out:
            self.printer.info("test", bare=True)
            output = out.getvalue()
            self.assertEqual(output.strip(), "test")

    def test_color_output(self):
        """Test colored output."""
        with captured_output() as out:
            self.printer.info("test", color="red")
            output = out.getvalue()
            self.assertIn(TextColors.CODES["red"], output)
            self.assertIn(TextColors.CODES["reset"], output)

    def test_copy(self):
        """Test printer copying."""
        copy = self.printer.copy()
        self.assertEqual(copy.verbosity, self.printer.verbosity)
        self.assertEqual(copy._formatter._fmt, self.printer._formatter._fmt)
        self.assertEqual(copy._name, self.printer._name)

class TestLoggerCopy(unittest.TestCase):
    """Test the context of a copied logger."""

    def setUp(self):
        self.printer = Logger(
            verbosity=Verbosity.WARNING,
            fmt="context",
            name="src",
            context="Original"
        )

    def test_copy_keeps_the_context_by_default(self):
        """Test that a copy inherits the context of its source."""
        self.assertEqual(self.printer.copy().context, "Original")

    def test_copy_context_replaces_it(self):
        """Test that a context given to copy() applies to the copy alone."""
        clone = self.printer.copy(context="Replaced")
        self.assertEqual(clone.context, "Replaced")
        self.assertEqual(self.printer.context, "Original")
        with captured_output() as out:
            clone.warning("through the copy")
        self.assertEqual(out.getvalue(), "[WARNING] (Replaced) through the copy\n")

class TestVerbositySwitch(unittest.TestCase):
    """Test verbosity switching context manager."""

    def test_switch_verbosity(self):
        """Test temporary verbosity switching."""
        printer = Logger(verbosity=Verbosity.INFO)

        self.assertEqual(printer.verbosity, Verbosity.INFO)

        with switch_verbosity(printer, Verbosity.DEBUG):
            self.assertEqual(printer.verbosity, Verbosity.DEBUG)

        self.assertEqual(printer.verbosity, Verbosity.INFO)

    def test_switch_verbosity_with_exception(self):
        """An exception raised in the block propagates and the verbosity is restored."""
        printer = Logger(verbosity=Verbosity.INFO)

        with captured_output() as out:
            with self.assertRaisesRegex(ValueError, "test error"):
                with switch_verbosity(printer, Verbosity.DEBUG):
                    raise ValueError("test error")

        self.assertEqual(out.getvalue(), "")
        self.assertEqual(printer.verbosity, Verbosity.INFO)

class TestDefaultFormat(unittest.TestCase):
    """Test default format setting."""

    def test_set_default_format(self):
        """Test setting default format."""
        set_default_log_format("detailed")
        printer = Logger()  # Should use new default
        self.assertEqual(
            printer._formatter._fmt,
            Logger.FORMATS["detailed"]
        )

        set_default_log_format("basic")  # Reset to default
        printer = Logger()
        self.assertEqual(
            printer._formatter._fmt,
            Logger.FORMATS["basic"]
        )

class TestGlobalSetVerbosity(unittest.TestCase):
    """Test the module-level verbosity setter."""

    def setUp(self):
        self.addCleanup(setattr, _LOGGER_, 'verbosity', _LOGGER_.verbosity)

    def test_set_verbosity_changes_the_global_logger(self):
        """Test that the global logger takes a name, a Verbosity and a level."""
        set_verbosity("DEBUG")
        self.assertEqual(_LOGGER_.verbosity, Verbosity.DEBUG)
        set_verbosity(Verbosity.WARNING)
        self.assertEqual(_LOGGER_.verbosity, Verbosity.WARNING)
        set_verbosity(30)
        self.assertEqual(_LOGGER_.verbosity, Verbosity.WARNING)

    def test_default_argument_is_info(self):
        """Test the default verbosity of the setter."""
        set_verbosity()
        self.assertEqual(_LOGGER_.verbosity, Verbosity.INFO)

    def test_unknown_verbosity_rejected(self):
        """Test rejection of an unknown verbosity name."""
        with self.assertRaises(ValueError):
            set_verbosity("INVALID")

class _Source(LoggingMixin):
    """LoggingMixin object carrying a context of its own."""

    def __init__(self, name, logger=None):
        self.name = name
        super().__init__(logger=logger)

    @property
    def log_context(self):
        return f"Source[{self.name}]"

class TestContextLoggerWrapper(unittest.TestCase):
    """Test message forwarding and context injection in ContextLoggerWrapper."""

    @unittest.expectedFailure
    def test_level_methods_carry_the_source_context(self):
        """A level method called on the wrapper logs under the source's context."""
        logger = Logger(verbosity=Verbosity.INFO, fmt="context", context="Shared")
        wrapper = ContextLoggerWrapper(logger, _Source("A"))
        with captured_output() as out:
            wrapper.info("forwarded")
        self.assertEqual(out.getvalue(), "[INFO] (Source[A]) forwarded\n")

    def test_reads_reach_the_wrapped_logger(self):
        """Test that attribute reads follow later changes to the logger."""
        logger = Logger(verbosity=Verbosity.WARNING, fmt="context")
        wrapper = ContextLoggerWrapper(logger, _Source("A"))
        self.assertEqual(wrapper.verbosity, Verbosity.WARNING)
        logger.verbosity = Verbosity.DEBUG
        self.assertEqual(wrapper.verbosity, Verbosity.DEBUG)

    def test_a_logging_mixin_object_gets_a_wrapper(self):
        """Test that a LoggingMixin object gets a wrapper pointing back at it."""
        source = _Source("C", logger=Logger(verbosity=Verbosity.INFO, fmt="context"))
        self.assertIsInstance(source.logger, ContextLoggerWrapper)
        self.assertIs(source.logger._source, source)

    def test_calling_the_wrapper_injects_the_source_context(self):
        """A call through the wrapper logs under the context of its source."""
        logger = Logger(verbosity=Verbosity.INFO, fmt="context", context="Shared")
        wrapper = ContextLoggerWrapper(logger, _Source("A"))
        with captured_output() as out:
            wrapper("from the wrapper", Verbosity.INFO)
        self.assertEqual(out.getvalue(), "[INFO] (Source[A]) from the wrapper\n")

    def test_the_wrapped_logger_context_is_restored_after_the_call(self):
        """The logger keeps its own context once the call returns."""
        logger = Logger(verbosity=Verbosity.INFO, fmt="context", context="Shared")
        wrapper = ContextLoggerWrapper(logger, _Source("A"))
        with captured_output():
            wrapper("from the wrapper", Verbosity.INFO)
        self.assertEqual(logger.context, "Shared")

    def test_two_sources_share_one_logger_with_their_own_context(self):
        """Two wrappers over one logger each log under their own context."""
        logger = Logger(verbosity=Verbosity.INFO, fmt="context")
        first = ContextLoggerWrapper(logger, _Source("A"))
        second = ContextLoggerWrapper(logger, _Source("B"))
        with captured_output() as out:
            first("one", Verbosity.INFO)
            second("two", Verbosity.INFO)
        self.assertEqual(
            out.getvalue(),
            "[INFO] (Source[A]) one\n[INFO] (Source[B]) two\n",
        )

class TestLoggerContextAssignment(unittest.TestCase):
    """Test assignment to the context of a logger."""

    def test_context_can_be_assigned_on_a_fresh_logger(self):
        """A context can be assigned to a logger that has not logged yet."""
        logger = Logger(verbosity=Verbosity.INFO, fmt="context")
        logger.context = "Assigned"
        self.assertEqual(logger.context, "Assigned")

# ---------------------------------------------------------------------------
# Pickling and multiprocessing
#
# Workers and the LoggingMixin subclass live at module level so that the
# "spawn" start method can pickle them into child processes. Every worker
# reports back through its return value or a queue and never relies on what
# the child printed: the child's stdout is captured in the child itself and
# shipped back as data.
# ---------------------------------------------------------------------------

def _log_in_child(logger, message, queue):
    """Log ``message`` in a child process and report the outcome via ``queue``."""
    try:
        with redirect_stdout(io.StringIO()) as out:
            logger.info(message)
        queue.put({
            'pid': os.getpid(),
            'context': logger.context,
            'output': out.getvalue(),
        })
    except Exception:
        queue.put({'error': traceback.format_exc()})


def _run_in_spawned_process(logger, message):
    """Run :func:`_log_in_child` in a spawned process and return its report."""
    ctx = multiprocessing.get_context('spawn')
    queue = ctx.Queue()
    process = ctx.Process(
        target=_log_in_child,
        args=(logger, message, queue),
    )
    process.start()
    process.join(timeout=10)
    if process.exitcode != 0:
        raise AssertionError(f"child process exited with code {process.exitcode}")
    return queue.get(timeout=1)


def _sum_batch(args):
    """Pool.map worker: log with a pickled Logger and return the batch sum."""
    batch_id, data, logger = args
    with redirect_stdout(io.StringIO()) as out:
        logger.info(f"Processing batch {batch_id} with {len(data)} items")
    return {
        'batch_id': batch_id,
        'pid': os.getpid(),
        'total': sum(data),
        'output': out.getvalue(),
    }


class _PickledProcessor(LoggingMixin):
    """LoggingMixin object shipped to Pool workers."""

    def __init__(self, name, samples):
        self.name = name
        self.samples = samples
        super().__init__(logger=Logger(verbosity=Verbosity.INFO, fmt="context"))

    @property
    def log_context(self):
        return f"Processor[{self.name}]"

    def process(self):
        with redirect_stdout(io.StringIO()) as out:
            self.logger.info(f"Processing {len(self.samples)} samples")
        return {
            'name': self.name,
            'pid': os.getpid(),
            'total': sum(self.samples),
            'output': out.getvalue(),
        }


def _process_in_worker(processor):
    """Pool.map worker: run a pickled :class:`_PickledProcessor`."""
    return processor.process()


class TestLoggerPickling(unittest.TestCase):
    """Logger, ContextLoggerWrapper and LoggingMixin objects survive pickling."""

    def test_round_trip_preserves_configuration(self):
        """Verbosity, format, name and the default context survive a round trip."""
        logger = Logger(
            verbosity=Verbosity.DEBUG,
            fmt="context",
            name="pickled",
            context="Sample[signal]",
            datefmt="%H:%M:%S",
        )
        clone = pickle.loads(pickle.dumps(logger))

        self.assertIsNot(clone, logger)
        self.assertEqual(clone.verbosity, Verbosity.DEBUG)
        self.assertEqual(clone._formatter._fmt, Logger.FORMATS["context"])
        self.assertEqual(clone._name, "pickled")
        self.assertEqual(clone._datefmt, "%H:%M:%S")
        self.assertEqual(clone.context, "Sample[signal]")

        with captured_output() as out:
            clone.debug("after unpickling")
        self.assertEqual(out.getvalue(), "[DEBUG] (Sample[signal]) after unpickling\n")

    def test_round_trip_after_logging_drops_the_lock(self):
        """A logger that already created its lock still pickles and logs again."""
        logger = Logger(verbosity=Verbosity.INFO, fmt="basic")
        with captured_output():
            logger.info("creates the lock")
        self.assertIsNotNone(logger._lock)

        clone = pickle.loads(pickle.dumps(logger))
        self.assertIsNone(clone._lock)
        with captured_output() as out:
            clone.info("logged by the clone")
        self.assertEqual(out.getvalue(), "[INFO] logged by the clone\n")
        self.assertIsNotNone(clone._lock)

    def test_context_logger_wrapper_pickles(self):
        """ContextLoggerWrapper round-trips with its logger and source intact."""
        source = _PickledProcessor("A", [1])
        wrapper = ContextLoggerWrapper(
            Logger(verbosity=Verbosity.WARNING, fmt="context", context="wrapped"),
            source,
        )
        clone = pickle.loads(pickle.dumps(wrapper))

        self.assertIsInstance(clone, ContextLoggerWrapper)
        self.assertIsInstance(clone._logger, Logger)
        self.assertIsNot(clone._logger, wrapper._logger)
        self.assertEqual(clone._source.name, "A")
        self.assertEqual(clone.verbosity, Verbosity.WARNING)
        self.assertEqual(clone.context, "wrapped")
        with captured_output() as out:
            clone.warning("forwarded")
        self.assertRegex(out.getvalue(), r"^\[WARNING\] \(.*\) forwarded\n$")

    def test_logging_mixin_object_pickles(self):
        """A LoggingMixin object round-trips and its wrapper points back at it."""
        processor = _PickledProcessor("B", [2, 3])
        clone = pickle.loads(pickle.dumps(processor))

        self.assertEqual(clone.samples, [2, 3])
        self.assertIsInstance(clone.logger, ContextLoggerWrapper)
        self.assertIs(clone.logger._source, clone)
        self.assertEqual(clone.logger.verbosity, Verbosity.INFO)
        with captured_output() as out:
            clone.logger.info("logged by the clone")
        self.assertIn("logged by the clone", out.getvalue())


class TestLoggerMultiprocessing(unittest.TestCase):
    """Loggers and LoggingMixin objects pickled into spawned workers log there."""

    def test_logger_logs_in_spawned_process(self):
        logger = Logger(verbosity=Verbosity.INFO, fmt="context", context="Parent")
        result = _run_in_spawned_process(logger, "hello from the child")

        self.assertNotIn('error', result, result.get('error'))
        self.assertNotEqual(result['pid'], os.getpid())
        self.assertEqual(result['context'], "Parent")
        self.assertEqual(result['output'], "[INFO] (Parent) hello from the child\n")

    def test_logger_logs_in_pool_map_workers(self):
        logger = Logger(verbosity=Verbosity.INFO, fmt="context", context="Batch")
        batches = [
            (1, list(range(100)), logger),
            (2, list(range(200)), logger),
            (3, list(range(150)), logger),
        ]
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=2) as pool:
            results = pool.map(_sum_batch, batches)

        self.assertEqual(
            [(r['batch_id'], r['total']) for r in results],
            [(1, 4950), (2, 19900), (3, 11175)],
        )
        for batch_id, data, _ in batches:
            result = results[batch_id - 1]
            self.assertNotEqual(result['pid'], os.getpid())
            self.assertEqual(
                result['output'],
                f"[INFO] (Batch) Processing batch {batch_id} with {len(data)} items\n",
            )

    def test_logging_mixin_object_logs_in_pool_map_workers(self):
        processors = [
            _PickledProcessor("A", [1, 2, 3]),
            _PickledProcessor("B", [4, 5, 6, 7]),
        ]
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=2) as pool:
            results = pool.map(_process_in_worker, processors)

        self.assertEqual([r['name'] for r in results], ["A", "B"])
        self.assertEqual([r['total'] for r in results], [6, 22])
        for processor, result in zip(processors, results):
            self.assertNotEqual(result['pid'], os.getpid())
            self.assertRegex(
                result['output'],
                rf"^\[INFO\] .*Processing {len(processor.samples)} samples\n$",
            )


if __name__ == '__main__':
    unittest.main()
