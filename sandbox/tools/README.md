# sandbox/tools

Programs installed into the sandbox image for the model to use.

- `html_to_pdf.py`, installed as `html_to_pdf`: renders a standalone HTML file to an A4 PDF with Paged.js in headless
  Chromium. It is the renderer the design tasks were scored with; its docstring lists exactly what it injects and
  which inputs it rejects.
