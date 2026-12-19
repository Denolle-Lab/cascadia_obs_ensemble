"""Figure files behind the page titles, and the three references that have no usable DOI record."""
import re
SRC = open("/wd1/mdenolle_data/paper_plan/paper_draft_1218/build_page.py").read()
FILE = {t: n for n, t in re.findall(r'A\(fig\("(\w+)", "Figure S?\d+", "([^"]+)"', SRC)}
EXTRA = """@phdthesis{Hutchinson2020thesis,
  author = {Hutchinson, Jesse},
  title = {{PhD thesis; event list of the 2010 seafloor array in Appendix A}},
  school = {University of Victoria},
  year = {2020},
  url = {https://dspace.library.uvic.ca/items/3843f4c4-3bbf-43d2-b242-b859b7134fcd}
}

@misc{USGS2020,
  author = {{U.S. Geological Survey}},
  title = {{Quaternary Fault and Fold Database for the Nation}},
  year = {2020},
  doi = {10.5066/P9BCVRCK}
}

@misc{MGL1211,
  author = {{Rolling Deck to Repository}},
  title = {{Cruise MGL1211, R/V Marcus G. Langseth}},
  year = {2012},
  doi = {10.7284/903113}
}

@misc{BCGS2026,
  author = {{British Columbia Geological Survey}},
  title = {{Geology Faults, British Columbia Digital Geology. Open Government Licence - British Columbia, downloaded 19 December 2026}},
  year = {2026},
  url = {https://catalogue.data.gov.bc.ca/dataset/geology-faults}
}
"""
