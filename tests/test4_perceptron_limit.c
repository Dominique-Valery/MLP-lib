#include <stdio.h>
#include <stdlib.h>
#include "../include/maths.h"


void forward_propagation(double W[], double X[], double b[], double Z[], double A[], int n_entrees, int m, int n_neurones){
     double WX[n_neurones * m];
     prodmatrix(W, X, WX, n_neurones, n_entrees, m);
     addition(Z, WX, b, 1, n_neurones, m);
     sigmoidmatrix(Z, A, n_neurones, m);
}

void back_propagation(double A[], double Y[], double dW[], double db[], double X_T[], int n_entrees, int m, int n_neurones){
     double dZ[n_neurones * m];
     soustraction(dZ, A, Y, 2, n_neurones, m);
     prodmatrix(dZ, X_T, dW, n_neurones, m, n_entrees);
     multiplication(dW, dW, &(double){1/m}, 0, n_neurones, n_entrees);

     for (int i = 0; i < n_neurones; i++){

          db[i] = 0;
          
          for (int j = 0; j < m; j++){
          
               db[i] += dZ[i * m + j]; 
          }

          db[i] /= m;
     }
}

void update(double W[], double b[], double dW[], int n_entrees, int n_neurones, double learning_rate){
     multiplication(dW, dW, &learning_rate, 0, n_neurones, n_entrees);
     soustraction(W, W, dW, 2, n_neurones, n_entrees);

     multiplication(db, db, &learning_rate, 0, n_neurones, n_entrees);
     soustraction(b, b, db, 2, n_neurones, n_entrees);
}

void percepteon(double W[], double b[], double X[], double Z[], double Y[], double X_T[], int n_iter, int n_entrees, int m, int n_neurones, double learning_rate){
     int a = 0;
     int n = 0;
     for (int i = 0; i < n_iter; i++){
          forward_propagation(W, X, b, Z, A, n_entrees, m);
          back_propagation(A, Y, dW, db, X_T, n_entrees, m);
          a++;
          if (a == 100){
               printf("Iteration %d, Coût N° %d = %f \n", i + 1, n + 1, loglossmatrix(A, Y, 1, m));
               a = 0;
               n++;
          }
          update(W, b, dW, db, n_entrees, learning_rate);
     }
     printf("Après %d, le coût final est %f", n_iter, loglossmatrix(A, Y, 1, m));
}

int main(void){
     double X[200] = { -4.77, -4.64, -4.53, -4.57, -4.78, -5.05, -5.05, -4.75, -4.25, -3.77, -3.51, -3.59, -3.93, -4.27, -4.34, -4.08, -3.65, -3.27, -3.14, -3.32, -3.68, -3.96, -3.94, -3.63, -3.22, -2.93, -2.93, -3.24, -3.62, -3.78, -3.61, -3.21, -2.84, -2.79, -3.05, -3.45, -3.65, -3.48, -3.06, -2.69, -2.68, -2.98, -3.37, -3.48, -3.24, -2.81, -2.51, -2.59, -2.95, -3.32, -3.35, -3.02, -2.60, -2.41, -2.66, -3.11, -3.31, -3.06, -2.60, -2.28, -2.43, -2.86, -3.19, -3.05, -2.60, -2.21, -2.26, -2.65, -3.03, -2.98, -2.56, -2.14, -2.14, -2.49, -2.88, -2.85, -2.46, -2.04, -2.04, -2.37, -2.74, -2.72, -2.35, -1.94, -1.96, -2.29, -2.64, -2.59, -2.22, -1.84, -1.90, -2.24, -2.55, -2.46, -2.08, -1.75, -1.86, -2.20, -2.46, -2.32, -5.93, -6.99, -5.54, -4.46, -5.85, -7.56, -6.26, -4.42, -4.87, -6.82, -6.68, -4.77, -4.38, -6.18, -7.23, -5.58, -4.16, -5.06, -6.95, -6.34, -4.64, -4.64, -6.49, -6.73, -4.97, -4.08, -5.59, -6.94, -5.66, -4.25, -4.68, -6.44, -6.22, -4.53, -4.72, -6.58, -6.45, -4.65, -4.36, -6.03, -6.61, -4.88, -4.22, -5.68, -6.66, -5.27, -4.13, -5.19, -6.65, -5.77, -4.23, -4.62, -6.36, -6.19, -4.46, -4.77, -6.56, -6.28, -4.48, -4.46, -6.17, -6.48, -4.74, -4.16, -5.66, -6.51, -5.06, -4.09, -5.26, -6.55, -5.54, -4.09, -4.69, -6.34, -5.99, -4.28, -4.79, -6.47, -6.04, -4.31, -4.53, -6.19, -6.26, -4.52, -4.17, -5.70, -6.38, -4.85, -4.05, -5.30, -6.42, -5.31, -4.02, -4.77, -6.29, -5.78, -4.17, -4.87, -6.38, -5.82};
     double Y[100] = {0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0};
     double X_T[200];
     transposee(X, X_T, 2, 100);
     double W[2], b[1];
     remptab(W, 1, 2);
     remptab(b, 1, 1);

     printf("Les poids sont W1 = %f, W2 = %f, et b = %f \n", W[0], W[1], b[0]);

     double A[100];
     double Z[100];
     double dW[2], db[1];

     perceptron(W, b, X, Z, Y, X_T, 8000, 2, 100, 1, 0.05);

     /*Claude, est-ce que le code est bon ?*/

     return 0;

}
