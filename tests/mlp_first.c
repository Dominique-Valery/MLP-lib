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

void rempcouche(Couche network[], int n_couches, int reference[], int m){

     for (int i = 0; i < n_couches; i++){
          network[i] = create_couche(reference[i], reference[i + 1], m);
     }
}

void liberer_couche_matrix(Couche couche[], int taille){
     for (int i = 0; i < taille; i++){
          liberer_couche(couche[i]);
     }
}

void forward_propagation(Couche network[], int n_couches, double X[], int m){
     double *pointeur;
     for (int i = 0; i < n_couches; i++){
          if (i == 0){
               *pointeur = X;
          }
          else {
               *pointeur = network[i - 1].A;
          }

          prodmatrix(network[i].W, *pointeur, network[i].Z, network[i].n_neurones, network[i].n_entrees, m);
          addition(network[i].Z, network[i].Z, network[i].b, 1, network[i].n_neurones, m);
          sigmoidmatrix(network[i].Z, network[i].A, network[i].n_neurones, m);
     }
}

int main(void){

     int m = 100;
     int architecture[] = {2, 4, 6, 6, 5, 2, 1};
     int n_couches = (sizeof(architecture) / sizeof(int) - 1);
     Couche mlp[n_couches];
     rempcouche(mlp, n_couches, architecture, m);

     liberer_couche_matrix(mlp, n_couches);
     return 0;
}


