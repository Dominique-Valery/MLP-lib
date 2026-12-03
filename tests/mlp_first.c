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
               pointeur = X;
          }
          else {
               pointeur = network[i - 1].A;
          }

          prodmatrix(network[i].W, pointeur, network[i].Z, network[i].n_neurones, network[i].n_entrees, m);
          addition(network[i].Z, network[i].Z, network[i].b, 1, network[i].n_neurones, m);
          sigmoidmatrix(network[i].Z, network[i].A, network[i].n_neurones, m);
     }
}

void back_propagation(Couche network[], double X[], double Y[], int n_couches, int m){

     double *pointeur, *transpo;
     for (int i = n_couches - 1; i >= 0; i--){
          transpo = malloc((network[i].n_entrees * m) * sizeof(double));
          if (i == 0){
               pointeur = X;
               transposee(pointeur, transpo, network[i].n_entrees, m);
          }
          else {
               pointeur = network[i - 1].A;
               transposee(pointeur, transpo, network[i].n_entrees, m);
          }
          if (i == n_couches - 1){
               soustraction(network[i].dZ, network[i].A, Y, 2, network[i].n_neurones, m);
          }
          else {
               double *W_T = malloc((network[i + 1].n_entrees * network[i + 1].n_neurones) * sizeof(double));
               transposee(network[i + 1].W, W_T, network[i + 1].n_neurones, network[i + 1].n_entrees);
               double *receiver = malloc((network[i + 1].n_entrees * m) * sizeof(double));
               dsigmoidmatrix(network[i].A, network[i].dZ, network[i].n_neurones, m);
               prodmatrix(W_T, network[i + 1].dZ, receiver, network[i + 1].n_entrees, network[i + 1].n_neurones, m);
               multiplication(network[i].dZ, receiver, network[i].dZ, 2, network[i].n_neurones, m);

               free(W_T);
               free(receiver);


          }

          prodmatrix(network[i].dZ, transpo, network[i].dW, network[i].n_neurones, m, network[i].n_entrees);
          multiplication(network[i].dW, network[i].dW, &(double){1.00/m}, 0, network[i].n_neurones, network[i].n_entrees);

          for (int j = 0; j < network[i].n_neurones; j++){

               network[i].db[j] = somme(&network[i].dZ[j * m], 1, m);
               network[i].db[j] /= m;
          }

          free(transpo);


     }

}

void update(double W[], double b[], double dW[], double db[], int n_entrees, int n_neurones, double learning_rate){
     multiplication(dW, dW, &learning_rate, 0, n_neurones, n_entrees);
     soustraction(W, W, dW, 2, n_neurones, n_entrees);

     multiplication(db, db, &learning_rate, 0, n_neurones, 1);
     soustraction(b, b, db, 2, n_neurones, 1);
}

void train(Couche network[], double X[], double Y[], int n_couches, int m, int n_iter, double learning_rate){

     int b = 0, n = 0;
     for (int x = 0; x < n_iter; x++){
          forward_propagation(network, n_couches, X, m);
          back_propagation(network, X, Y, n_couches, m);

          for (int a = 0; a < n_couches; a++){
               update(network[a].W, network[a].b, network[a].dW, network[a].db, network[a].n_entrees, network[a].n_neurones, learning_rate);
          }
          b++;
          if (b == 100){
               printf("Iteration %d, Coût N° %d = %f \n", x + 1, n + 1, loglossmatrix(network[n_couches - 1].A, Y, 1, m));
               b = 0;
               n++;
          }
     }

     printf("Après %d itération, le coût final est %f\n", n_iter, loglossmatrix(network[n_couches - 1].A, Y, 1, m));

}

void accuracy(Couche network[], double X[], double Y[], int m, int n_couches){
     forward_propagation(network, n_couches, X, m);
     int a, b = 0;
     for (int i = 0; i < m; i++){
          if (network[n_couches - 1].A[i] >= 0.5){
              a = 1;
          }
          else {
              a = 0;
          }

          if (a == Y[i]){
              b++;
          }
     }
     printf("La précision du reseau sur ce dataset est de %.5f%% \n", ((double)b / m) * 100);
}

int main(void){

     double X[200] = {7.2, 2.8, 3.6, 1.1, 7.9, 2.8, 1.5, 8.3, 1.6, 8.2, 1.8, 8.0, 2.9, 2.3,7.1, 7.9, 8.4, 0.9, 2.7, 2.9, 8.7, 7.3, 7.4, 7.8, 7.4, 8.5, 3.2, 7.3, 8.6, 7.5, 1.1, 3.0, 3.5, 6.2, 1.0, 8.2, 7.8, 1.7, 2.4, 6.9, 2.2, 3.0, 7.4, 8.1, 1.9, 7.3, 6.4, 1.8, 3.1, 7.9, 6.9, 7.5, 6.6, 7.0, 8.1, 3.6, 7.6, 7.4, 1.4, 8.0, 2.4, 8.0, 2.5, 1.7, 1.7, 2.7, 6.9, 7.6, 7.5, 7.2, 7.0, 2.8, 0.9, 3.7, 2.1, 2.3, 2.6, 7.3, 1.7, 8.4, 8.1, 2.7, 2.0, 2.8, 2.4, 7.2, 7.9, 1.6, 1.4, 1.7, 7.2, 6.9, 8.1, 1.9, 2.6, 7.7, 4.2, 3.0,1.9, 7.1, 2.4, 3.7, 7.1, 3.8, 8.6, 2.0, 7.1, 2.3, 5.1, 7.8, 2.5, 7.4, 2.4, 7.5, 6.7, 1.8, 2.0, 6.3, 8.1, 1.8, 1.5, 8.6, 1.9, 3.4, 7.7, 8.2, 7.5, 1.3, 6.5, 7.5, 1.2, 2.7, 6.8, 8.3, 7.2, 2.9, 2.9, 7.6, 3.2, 2.8, 3.2, 3.0, 2.7, 7.4, 2.9, 7.2, 7.4, 7.8, 8.9, 2.3, 7.0, 3.0, 1.6, 2.8, 1.1, 8.1, 2.0, 1.7, 2.4, 8.2, 8.6, 2.8, 1.9, 2.3, 3.5, 3.3, 7.6, 6.7, 7.1, 6.8, 3.2, 6.9, 6.7, 3.3, 8.0, 3.2, 2.3, 8.3, 7.4, 6.1, 8.3, 2.0, 6.3, 8.1, 6.8, 2.4, 7.3, 3.3, 7.7, 7.1, 3.7, 7.4, 2.4, 6.5, 3.8, 6.8, 3.5, 8.5, 1.6, 2.7};
     double Y[100] = {1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1};

     int m = 100;
     int architecture[] = {2, 4, 6, 8, 9, 9, 10, 9, 9, 8, 6, 4, 3, 1};
     int n_couches = (sizeof(architecture) / sizeof(int) - 1);
     Couche mlp[n_couches];
     rempcouche(mlp, n_couches, architecture, m);
     multiplication(X, X, &(double){1 / 100}, 0, 2, m);

     train(mlp, X, Y, n_couches, m, 100000000, 5);

     accuracy(mlp, X, Y, m, n_couches);

     liberer_couche_matrix(mlp, n_couches);
     return 0;
}


