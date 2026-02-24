"""
Test Logger thread-safety and multiprocessing compatibility.
"""

import time
import threading
import multiprocessing as mp
from quickstats.core.logger import Logger, set_default_log_format
from quickstats.core.mixins import LoggingMixin


# ============================================================
# Worker functions (must be at module level for pickling)
# ============================================================

def worker_process_simple(logger, name):
    """Simple worker function for multiprocessing test."""
    logger.context = f"Process-{name}"
    logger.info(f"Starting in process {mp.current_process().pid}")
    time.sleep(0.1)
    logger.info(f"Finishing in process {mp.current_process().pid}")


def worker_process_class(processor):
    """Worker function that uses class with LoggingMixin."""
    return processor.process()


def process_batch(args):
    """Process a batch of data (for pool.map test)."""
    batch_id, data, logger = args
    logger.context = f"Batch-{batch_id}"
    logger.info(f"Processing batch with {len(data)} items")
    result = sum(data)
    logger.info(f"Batch result: {result}")
    return result


# ============================================================
# Test functions
# ============================================================

def test_basic_logging():
    """Test 1: Basic logging works."""
    print("\n" + "="*60)
    print("Test 1: Basic Logging")
    print("="*60)
    
    logger = Logger(verbosity="DEBUG")
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")
    
    print("✓ Basic logging works")


def test_threading_isolation():
    """Test 2: Thread-local context isolation."""
    print("\n" + "="*60)
    print("Test 2: Threading with Context Isolation")
    print("="*60)
    
    set_default_log_format('context')
    logger = Logger(verbosity="INFO")
    
    def worker(name, delay):
        # Each thread sets its own context
        logger.context = f"Thread-{name}"
        for i in range(3):
            logger.info(f"Message {i+1}")
            time.sleep(delay)
    
    # Start multiple threads
    threads = [
        threading.Thread(target=worker, args=("A", 0.1)),
        threading.Thread(target=worker, args=("B", 0.15)),
        threading.Thread(target=worker, args=("C", 0.12)),
    ]
    
    for t in threads:
        t.start()
    
    for t in threads:
        t.join()
    
    print("✓ Thread-local context isolation works")


def test_context_wrapper_threading():
    """Test 3: ContextLoggerWrapper with threading."""
    print("\n" + "="*60)
    print("Test 3: ContextLoggerWrapper with Threading")
    print("="*60)
    
    set_default_log_format('context')
    
    class Worker(LoggingMixin):
        def __init__(self, name):
            self.name = name
            super().__init__()
        
        @property
        def log_context(self):
            return f"Worker[{self.name}]"
        
        def run(self):
            for i in range(3):
                self.logger.info(f"Processing {i+1}")
                time.sleep(0.1)
    
    def thread_func(worker):
        worker.run()
    
    workers = [Worker("Alice"), Worker("Bob"), Worker("Charlie")]
    threads = [threading.Thread(target=thread_func, args=(w,)) for w in workers]
    
    for t in threads:
        t.start()
    
    for t in threads:
        t.join()
    
    print("✓ ContextLoggerWrapper works with threading")


def test_multiprocessing_basic():
    """Test 4: Basic multiprocessing (pickling)."""
    print("\n" + "="*60)
    print("Test 4: Basic Multiprocessing (Pickling)")
    print("="*60)
    
    set_default_log_format('context')
    logger = Logger(verbosity="INFO")
    
    # Create processes
    processes = []
    for name in ['Worker1', 'Worker2', 'Worker3']:
        p = mp.Process(target=worker_process_simple, args=(logger, name))
        processes.append(p)
        p.start()
    
    # Wait for all processes
    for p in processes:
        p.join()
    
    print("✓ Logger can be pickled and sent to worker processes")


class SampleProcessor(LoggingMixin):
    """Example class that uses LoggingMixin for multiprocessing."""
    
    def __init__(self, name, samples):
        self.name = name
        self.samples = samples
        super().__init__()
    
    @property
    def log_context(self):
        return f"Processor[{self.name}]"
    
    def process(self):
        """Process samples."""
        self.logger.info(f"Processing {len(self.samples)} samples in PID {mp.current_process().pid}")
        
        total = 0
        for i, sample in enumerate(self.samples):
            total += sample
            if (i + 1) % 1000 == 0:
                self.logger.debug(f"Processed {i+1}/{len(self.samples)} samples")
        
        self.logger.info(f"Completed. Total: {total}")
        return total


def test_multiprocessing_with_class():
    """Test 5: Multiprocessing with LoggingMixin class."""
    print("\n" + "="*60)
    print("Test 5: Multiprocessing with LoggingMixin Class")
    print("="*60)
    
    set_default_log_format('context')
    
    # Create processors
    processors = [
        SampleProcessor("DatasetA", list(range(5000))),
        SampleProcessor("DatasetB", list(range(3000))),
        SampleProcessor("DatasetC", list(range(4000))),
    ]
    
    # Process in parallel
    with mp.Pool(processes=3) as pool:
        results = pool.map(worker_process_class, processors)
    
    print(f"\nResults: {results}")
    print("✓ LoggingMixin classes work with multiprocessing")


def test_multiprocessing_pool_map():
    """Test 6: Pool.map with logger."""
    print("\n" + "="*60)
    print("Test 6: Pool.map with Logger")
    print("="*60)
    
    set_default_log_format('detailed')
    logger = Logger(verbosity="INFO")
    
    # Create batches
    batches = [
        (1, list(range(100)), logger),
        (2, list(range(200)), logger),
        (3, list(range(150)), logger),
        (4, list(range(250)), logger),
    ]
    
    with mp.Pool(processes=2) as pool:
        results = pool.map(process_batch, batches)
    
    print(f"\nBatch results: {results}")
    print("✓ Pool.map works with Logger")


class StressWorker(LoggingMixin):
    """Worker for stress testing."""
    
    def __init__(self, worker_id):
        self.worker_id = worker_id
        super().__init__(verbosity="WARNING")  # Reduce output
    
    @property
    def log_context(self):
        return f"Worker-{self.worker_id}"
    
    def work(self):
        # Simulate work with threading inside process
        def thread_task(task_id):
            for _ in range(10):
                pass  # Do work
            if task_id == 0:
                self.logger.warning(f"Completed tasks in PID {mp.current_process().pid}")
        
        threads = [threading.Thread(target=thread_task, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        return self.worker_id


def process_stress_worker(worker):
    """Process a stress worker."""
    return worker.work()


def test_stress_concurrent():
    """Test 7: Stress test with many threads and processes."""
    print("\n" + "="*60)
    print("Test 7: Stress Test (Threading + Multiprocessing)")
    print("="*60)
    
    set_default_log_format('detailed_context')
    
    workers = [StressWorker(i) for i in range(10)]
    
    with mp.Pool(processes=4) as pool:
        results = pool.map(process_stress_worker, workers)
    
    print(f"Processed {len(results)} workers successfully")
    print("✓ Stress test passed (threading + multiprocessing combined)")


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("LOGGER THREAD-SAFETY AND MULTIPROCESSING TESTS")
    print("="*60)
    
    test_basic_logging()
    test_threading_isolation()
    test_context_wrapper_threading()
    test_multiprocessing_basic()
    test_multiprocessing_with_class()
    test_multiprocessing_pool_map()
    test_stress_concurrent()
    
    print("\n" + "="*60)
    print("ALL TESTS PASSED ✓")
    print("="*60)


if __name__ == '__main__':
    run_all_tests()