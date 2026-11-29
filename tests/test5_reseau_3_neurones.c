#include <stdio.h>
#include <stdlib.h>
#include "../include/maths.h"


void forward_propagation(double W1[], double X[], double b1[], double Z1[], double A1[],double W2[], double b2[], double Z2[], double A2[], int n_entrees, int m, int n_neurones_couche1, int n_neurones_couche2){
     /*Couche 1*/

     double W1X[n_neurones_couche1 * m];
     prodmatrix(W1, X, W1X, n_neurones_couche1, n_entrees, m);
     addition(Z1, W1X, b1, 1, n_neurones_couche1, m);
     sigmoidmatrix(Z1, A1, n_neurones_couche1, m);

     /*Deuxieme couche*/

     double W2A1[n_neurones_couche2 * m];
     prodmatrix(W2, A1, W2A1, n_neurones_couche2, n_neurones_couche1, m);
     addition(Z2, W2A1, b2, 1, n_neurones_couche2, m);
     sigmoidmatrix(Z2, A2, n_neurones_couche2, m);
}

void back_propagation(double A1[], double Y[], double dW1[], double db1[], double W2[], double A2[], double dW2[], double db2[], double X_T[], int n_entrees, int m, int n_neurones_couche1, int n_neurones_couche2){
     double dZ2[n_neurones_couche2 * m];
     double A1_T[m * n_neurones_couche1];
     transposee(A1, A1_T, n_neurones_couche1, m);
     soustraction(dZ2, A2, Y, 2, n_neurones_couche2, m);
     prodmatrix(dZ2, A1_T, dW2, n_neurones_couche2, m, n_neurones_couche1);
     multiplication(dW2, dW2, &(double){1.00/m}, 0, n_neurones_couche2, n_neurones_couche1);

     for (int i = 0; i < n_neurones_couche2; i++){

          db2[i] = 0;
          
          for (int j = 0; j < m; j++){
          
               db2[i] += dZ2[i * m + j]; 
          }

          db2[i] /= m;
     }

     double dZ1[n_neurones_couche1 * m];
     double dW2Z2[n_neurones_couche1 * m];
     double W2_T[n_neurones_couche1 * n_neurones_couche2];
     transposee(W2, W2_T, n_neurones_couche2, n_neurones_couche1);
     prodmatrix(W2_T, dZ2, dW2Z2, n_neurones_couche1, n_neurones_couche2, m);
     dsigmoidmatrix(A1, dZ1, n_neurones_couche1, m);
     multiplication(dZ1, dW2Z2, dZ1, 2, n_neurones_couche1, m);
     prodmatrix(dZ1, X_T, dW1, n_neurones_couche1, m, n_entrees);
     multiplication(dW1, dW1, &(double){1.00/m}, 0, n_neurones_couche1, n_entrees);

     for (int i = 0; i < n_neurones_couche1; i++){

          db1[i] = 0;
          db1[i] = somme(&dZ1[i * m], 1, m);
          db1[i] /= m;
     }
}

void update(double W[], double b[], double dW[], double db[], int n_entrees, int n_neurones, double learning_rate){
     multiplication(dW, dW, &learning_rate, 0, n_neurones, n_entrees);
     soustraction(W, W, dW, 2, n_neurones, n_entrees);

     multiplication(db, db, &learning_rate, 0, n_neurones, 1);
     soustraction(b, b, db, 2, n_neurones, 1);
}

void mlp(double W1[], double X[], double Y[], double b1[], double Z1[], double A1[], double W2[], double b2[], double Z2[], double A2[], double dW1[], double db1[], double dW2[], double db2[], double X_T[], int n_entrees, int m, int n_neurones_couche1, int n_neurones_couche2, double learning_rate, int n_iter){
     int a = 0;
     int n = 0;
     for (int i = 0; i < n_iter; i++){
          forward_propagation(W1, X, b1, Z1, A1, W2, b2, Z2, A2, n_entrees, m, n_neurones_couche1, n_neurones_couche2);
          back_propagation(A1, Y, dW1, db1, W2, A2, dW2, db2, X_T, n_entrees, m, n_neurones_couche1, n_neurones_couche2);
          a++;
          if (a == 100){
               printf("Iteration %d, Coût N° %d = %f \n", i + 1, n + 1, loglossmatrix(A2, Y, 1, m));
               a = 0;
               n++;
          }
          update(W1, b1, dW1, db1, n_entrees, n_neurones_couche1, learning_rate);
          update(W2, b2, dW2, db2, n_neurones_couche1, n_neurones_couche2, learning_rate);
     }
     printf("Après %d, le coût final est %f\n", n_iter, loglossmatrix(A2, Y, 1, m));

}

void accuracy(double W1[], double X[], double b1[], double Z1[], double A1[], double W2[], double b2[], double Z2[], double A2[], int n_entrees, int m, int n_neurones_couche1, int n_neurones_couche2, double Y[]){
     forward_propagation(W1, X, b1, Z1, A1, W2, b2, Z2, A2, n_entrees, m, n_neurones_couche1, n_neurones_couche2);
     int a;
     double b = 0;
     for (int i = 0; i < m; i++){
          if (A2[i] >= 0.5){
               a = 1;
          }
          else {
               a = 0;
          }

          if (a == Y[i]){
               b++;
          }
     }
     printf("la précision du reseau sur ce dataset est de %f % \n", (((double)b / m) * 100));
}

int main(void){
     double X[200] = {7.2, 2.8, 3.6, 1.1, 7.9, 2.8, 1.5, 8.3, 1.6, 8.2, 1.8, 8.0, 2.9, 2.3, 7.1, 7.9, 8.4, 0.9, 2.7, 2.9, 8.7, 7.3, 7.4, 7.8, 7.4, 8.5, 3.2, 7.3, 8.6, 7.5, 1.1, 3.0, 3.5, 6.2, 1.0, 8.2, 7.8, 1.7, 2.4, 6.9, 2.2, 3.0, 7.4, 8.1, 1.9, 7.3, 6.4, 1.8, 3.1, 7.9, 6.9, 7.5, 6.6, 7.0, 8.1, 3.6, 7.6, 7.4, 1.4, 8.0, 2.4, 8.0, 2.5, 1.7, 1.7, 2.7, 6.9, 7.6, 7.5, 7.2, 7.0, 2.8, 0.9, 3.7, 2.1, 2.3, 2.6, 7.3, 1.7, 8.4, 8.1, 2.7, 2.0, 2.8, 2.4, 7.2, 7.9, 1.6, 1.4, 1.7, 7.2, 6.9, 8.1, 1.9, 2.6, 7.7, 4.2, 3.0, 1.9, 7.1, 2.4, 3.7, 7.1, 3.8, 8.6, 2.0, 7.1, 2.3, 5.1, 7.8, 2.5, 7.4, 2.4, 7.5, 6.7, 1.8, 2.0, 6.3, 8.1, 1.8, 1.5, 8.6, 1.9, 3.4, 7.7, 8.2, 7.5, 1.3, 6.5, 7.5, 1.2, 2.7, 6.8, 8.3, 7.2, 2.9, 2.9, 7.6, 3.2, 2.8, 3.2, 3.0, 2.7, 7.4, 2.9, 7.2, 7.4, 7.8, 8.9, 2.3, 7.0, 3.0, 1.6, 2.8, 1.1, 8.1, 2.0, 1.7, 2.4, 8.2, 8.6, 2.8, 1.9, 2.3, 3.5, 3.3, 7.6, 6.7, 7.1, 6.8, 3.2, 6.9, 6.7, 3.3, 8.0, 3.2, 2.3, 8.3, 7.4, 6.1, 8.3, 2.0, 6.3, 8.1, 6.8, 2.4, 7.3, 3.3, 7.7, 7.1, 3.7, 7.4, 2.4, 6.5, 3.8, 6.8, 3.5, 8.5, 1.6, 2.7};
     double Y[100] = {1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1};
     for (int i = 0; i < 200; i++){ 
          X[i] = ((X[i] - 5) / 2.5);
     }
     double X_T[200];
     transposee(X, X_T, 2, 100);
     double W1[30], b1[15];
     remptab(W1, 15, 2);
     remptab(b1, 15, 1);
     double W2[15], b2[1];
     remptab(W2, 1, 15);
     remptab(b2, 1, 1);

     printf("Les poids sont W111 = %f, W112 = %f, W121 = %f , W122 = %f et b11 = %f et b12 = %f, et W21 = %f, W22 = %f et b2 = %f  \n", W1[0], W1[1], W1[2], W1[3], b1[0], b1[1], W2[0], W2[1], b2[0]);

     double A1[1500];
     double Z1[1500];
     double dW1[30], db1[15];
     double A2[100];
     double Z2[100];
     double dW2[15], db2[1];

     mlp(W1, X, Y, b1, Z1, A1, W2, b2, Z2, A2, dW1, db1, dW2, db2, X_T, 2, 100, 15, 1, 0.5, 80000);

     accuracy(W1, X, b1, Z1, A1, W2, b2, Z2, A2, 2, 100, 15, 1, Y);

     /*Claude, est-ce que le code est bon ?*/

     return 0;

}
