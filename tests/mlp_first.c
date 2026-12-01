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

Couche create_couche(int n_entrees, int n_neurones, int m){
     Couche couche;
     couche.n_entrees = n_entrees;
     couche.n_neurones = n_neurones;
     couche.W = malloc((n_neurones * n_entrees) * sizeof(double));
     couche.b = malloc(n_neurones * sizeof(double));
     couche.dW = malloc((n_neurones * n_entrees) * sizeof(double));
     couche.db = malloc(n_neurones * sizeof(double));
     couche.Z = malloc((n_neurones * m) * sizeof(double));
     couche.A = malloc((n_neurones * m) * sizeof(double));
     couche.dZ = malloc((n_neurones * m) * sizeof(double));

     remptab(couche.W, n_neurones, n_entrees);
     remptab(couche.b, n_neurones, 1);

     return couche;
}

void liberer_couche(Couche couche){
     free(couche.W);
     free(couche.A);
     free(couche.Z);
     free(couche.b);
     free(couche.dW);
     free(couche.db);
     free(couche.dZ);
}

int main(void){

     Couche couche1;
     couche 1 = create_couche(9, 8, 100);
     printf("Couche W de couche1 :\n");
     printt(couche1.W, 8, 9);
     printf("Couche b de couche1 :\n");
     printt(couche1.b, 8, 1);

     liberer_couche(couche1);
     
     return 0;
}


