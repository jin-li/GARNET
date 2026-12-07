REPORT := vv-c5g7-td
include ../vv-common/report.mk

# TD0-2 spatial order (s = 1, 2, 4) from data/full/; tables/mesh_order*.tex
figures: mesh_order mesh_order_steady
.PHONY: mesh_order mesh_order_steady
mesh_order:
	$(ENV) $(PYTHON) mesh_order.py > /dev/null

# steady ladder analysis from data/mesh_order_steady/ (no solves)
mesh_order_steady:
	$(ENV) $(PYTHON) mesh_order_steady.py analyze > /dev/null
