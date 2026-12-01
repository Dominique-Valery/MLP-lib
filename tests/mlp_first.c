#include <stdlib.h>
#include <stdio.h>
#include "../include/maths.h"

typedef struct {
     double *W;
     double *b;
     double *Z;
     double *A;
     double *dZ;
     double *dW;
     double *db;
     int n_entrees;
     int n_neurones;
} Couche;
