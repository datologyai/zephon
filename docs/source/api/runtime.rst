Runtime and tuning
==================

How a pipeline executes, what it reports while running, and what it checks
before it starts. The guide covers these in
:doc:`../pipelines/inspecting_and_tuning_pipelines` and
:doc:`../pipelines/distributed_training`.

Runtime options
---------------

Set ``mp_context`` to choose the start method for operator workers and token
calibration. MTP inherits this setting by default. Set ``mtp_mp_context``
to choose a different start method for the process that runs the pipeline.
On Linux, Zephon refuses to fork MTP when it detects an initialized NVIDIA CUDA
driver. Even a framework's GPU availability check can initialize the driver.
Zephon's check does not initialize CUDA and lets startup proceed if the
driver state is unavailable.
Set ``mtp_mp_context`` to ``"spawn"`` or ``"forkserver"`` in GPU trainers. The MTP
process can still fork its own CPU workers. Zephon also checks its own obstore
calls before starting any process with ``fork``.

.. automodule:: zephon.options
   :members:
   :show-inheritance:

.. py:data:: IpcTransport
   :type: Literal['socketpair', 'pipe']

   Transport for the process runner's and MTP's IPC queues.

Observability
-------------

.. automodule:: zephon.observability
   :members:
   :show-inheritance:

.. autoclass:: zephon.observability.stats.StageSummary
   :members:

.. autoclass:: zephon.observability.stats.NodeSummary
   :members:

.. autoclass:: zephon.observability.stats.NodeMetricsDelta
   :members:

Validation
----------

.. automodule:: zephon.validation
   :members:
   :show-inheritance:

Debugging
---------

Diagnostics for a run that leaks or hangs on shutdown.

.. autofunction:: zephon.debug.install_debug_hooks
.. autofunction:: zephon.debug.dump_semaphore_registry
.. autofunction:: zephon.debug.dump_semaphore_leak_report
