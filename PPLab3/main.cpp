#include "console.h"
#include <omp.h>

#ifndef _OPENMP
#error Enable OpenMP support in the project settings.
#endif

int main() {
	initializeConsole();
	omp_set_dynamic(0);
	runMenu();
	return 0;
}
