# Notebooks

Notebooks show how to use the public functions. Their folders are those of the
source: `distributed_applications_tutorials/<part>/` and
`processing_functions_tutorials/<part>/`. Start from
[`notebook_template.ipynb`](notebook_template.ipynb).

- **Do not commit outputs.** `nbstripout` in pre-commit removes them.
- **A notebook runs without a user.** CI runs all notebooks. Use
  `%matplotlib inline`. `%matplotlib widget` and `%matplotlib notebook` wait for
  a browser and stop the run.
- `ipywidgets` are permitted, but no result can depend on a click. Calculate the
  result first, and show a static figure also.
- Run notebooks one after the other, with a time limit for each cell. Many
  imaging notebooks at the same time use all the memory.
- Get data with `toolviper.utils.data.download`. Do not use a path on your
  computer.
