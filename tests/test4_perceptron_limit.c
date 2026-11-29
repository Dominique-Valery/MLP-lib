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

     for (int i = 0; i < n_neurones; i++
