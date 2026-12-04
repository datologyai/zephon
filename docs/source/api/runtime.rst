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

In scripts, put the training entry point under ``if __name__ == "__main__":``
when using ``spawn``, ``forkserver``, or ``fork`` workers with S3, GCS or Azure
sources. Zephon starts a helper with ``spawn`` to discover these cloud sources
before forking workers.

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
