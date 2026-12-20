How to contribute
=================

We want tsfresh to become the biggest archive of feature extraction methods in python. To achieve this goal, we need
your help!

All contributions, bug reports, bug fixes, documentation improvements, enhancements and ideas are welcome. If you
want to add one or two interesting feature calculators, implement a new feature selection process or just fix 1-2 typos,
your help is appreciated.

If you want to help, just create a pull request on our github page. To the new user, working with Git can sometimes be
confusing and frustrating. If you are not familiar with Git you can also contact us by :ref:`email <authors>`.


Guidelines
''''''''''

There are three general coding paradigms that we believe in:

    1. **Keep it simple**. We believe that *"Programs should be written for people to read, and only incidentally for
       machines to execute."*.

    2. **Keep it documented** by at least including a docstring for each method and class. Do not describe what you are
       doing but why you are doing it.

    3. **Keep it tested**. We aim for a high test coverage.


There are two important copyright guidelines:

    4. Please do not include any data sets for which a licence is not available or commercial use is even prohibited.
       Those can undermine the licence of the whole projects.

    5. Do not use code snippets for which a licence is not available (e.g. from stackoverflow) or commercial use is
       even prohibited. Those can undermine the licence of the whole projects.

Further, there are some technical decisions we made:

    6. Clear the Output of iPython notebooks. This improves the readability of related Git diffs.


Installation
''''''''''''

We use `uv <https://docs.astral.sh/uv/>`_ to manage the development environment.
Install all the relevant python packages with

.. code::

    cd /path/to/tsfresh
    uv sync
    uv run pre-commit install


``uv sync`` creates a virtual environment in ``.venv`` with tsfresh installed in editable mode, so changes to the code
directly show up for example in your test run. It also installs the ``dev`` dependency group with all test
requirements and pre-commit. Dependencies are pinned in ``uv.lock``; after changing the dependencies in
``pyproject.toml``, update it with ``uv lock``.

If you prefer plain pip (version 25.1 or newer), you can install the same with ``pip install -e . --group dev``.


Test framework
''''''''''''''

After making your changes, you probably want to test your changes locally. To run our comprehensive suite of unit tests
you have to:


.. code::

    uv run pytest


To test changes with another Python version, pass it to ``uv run``. uv downloads the interpreter if needed:


.. code::

    uv run --python 3.10 pytest


The supported Python versions are listed in the classifiers of
`pyproject.toml <https://github.com/blue-yonder/tsfresh/blob/main/pyproject.toml>`_.
To check that tsfresh still works with the oldest supported versions of its dependencies, run:


.. code::

    uv run --python 3.10 --resolution lowest-direct pytest


Documentation
'''''''''''''

Build the documentation after installing as described above with


.. code::

    cd docs
    uv run --extra docs make html

The finished documentation can be found in the docs/_build/html folder.


Styling
'''''''

We use black and isort for styling. They are automatically triggered on every commit after having installed pre-commit
(as described above).


We are looking forward to hear from you! =)


PR Descriptions
'''''''''''''''

The PR should have a clear and descriptive title, along with a detailed description of the changes made, the problem being addressed, and any relevant tips for reviewers. An example of what this might look like is `here. <https://github.com/blue-yonder/tsfresh/pull/994#issue-1509962136>`_
