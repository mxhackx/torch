include ../project.mk
export NAME

.PHONY: all site doxygen clean

all: site doxygen

site:
	python3 ../tools/apply_name.py
	python3 build_site.py

doxygen:
	mkdir -p build
	doxygen Doxyfile

clean:
	rm -rf build
