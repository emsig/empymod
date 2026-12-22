#CC= /opt/local/bin/gcc-mp-13

all: fields.so reflections.so greenfct.so wavenumber.so

fields.so: fields.o
	gcc -shared -o $@ fields.o -lm

reflections.so: reflections.o
	gcc -shared -o $@ reflections.o -lm

greenfct.so: greenfct.o reflections.o fields.o
	gcc -shared -o $@ $^ -lm

wavenumber.so: wavenumber.o greenfct.o reflections.o fields.o
	gcc -shared -o $@ $^ -lm

#CFLAGS= -fPIC -Ofast -ftree-loop-vectorize -fopt-info-optimized  -fopt-info-vec-missed  -march=znver2
#-fopt-info-optimized -fopenmp
CFLAGS= -fPIC -Ofast -ftree-loop-vectorize -ffast-math -fopt-info-optimized -funroll-all-loops 
# Portable (gcc, clang). -fcx-fortran-rules: complex * and / inline, as Numba
# does; strict C99 calls __muldc3/__divdc3 and is ~2x slower. It has to come
# after -ffast-math, which on its own divides naively (can overflow).
# -ffast-math: as Numba's fastmath; does not support infinities, the first
# layer (depth[0] = -inf) therefore has to be treated explicitly.
CFLAGS= -fPIC -O3 -ffast-math -fcx-fortran-rules
#CFLAGS= -fPIC -O0 -g

.SUFFIXES : .o .c 
.c.o    :
	$(CC) -c $(CFLAGS) $(OPTC) $<

clean:
	rm -f *.o

deepclean:
	rm -rf *.o *.so __pycache__

