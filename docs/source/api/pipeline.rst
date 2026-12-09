Pipeline
========

The operator chain that turns a curriculum into training batches. The guide
covers it in :doc:`../pipelines/index`. Raw iteration yields a
:class:`~zephon.SampleRecord` or :class:`~zephon.SampleBatch`. Iterating
the handle returned by :meth:`~zephon.Pipeline.collate` yields the
collator's return type.

.. autoclass:: zephon.Pipeline
   :members:
   :inherited-members:

.. autoclass:: zephon.pipeline.CollatedPipeline
   :members:

.. autoclass:: zephon.pipeline.Branch
   :members:
   :inherited-members:
