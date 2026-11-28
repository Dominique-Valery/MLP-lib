n#include <stdio.h>
#include "../include/maths.h"
#include <stdlib.h>

void forward_propagation(double W[], double X[], double b[], double Z[], double A[], int n_entree, m){
     double WX[m];
     prodmatrix(W, X, WX, 1, 2, m);
     addition(Z, WX, b, 2, 1, m);
     sigmoidmatrix(Z, A, 1, m);
   }

void back_propagation(double A[], double Z[], double b[], double W[], double Y[], double dW[], double db[], double X_T[], int n_entrees, int m){
    double dZ[1, m];
    double inv_m = 1.0/m;
    soustraction(dZ, A, Y, 1, 1, m);
    prodmatrix(dZ, X_T, dW, 1, m, 2);
    multiplication(dW, dW, &inv_m, 0, 1, m);
    db[0] = somme(dZ, 1, m)/m;
}
int main(void){
    double X[40] = {
/* x1 */ 2.6, 2.9, 4.7, 7.0, 2.5, 2.1, 6.5, 7.1, 5.6, 2.5,
         0.8, 8.0, 2.1, 6.1, 2.3, 5.3, 2.6, 1.3, 7.0, 5.9,
/* x2 */ 3.7, 2.8, 6.5, 7.1, 2.8, 1.6, 6.9, 6.8, 6.6, 3.1,
         1.3, 6.3, 1.9, 6.3, 1.7, 6.8, 1.7, 2.1, 7.8, 7.2
      };

     double y[20] = {
         0, 0, 1, 1, 0, 0, 1, 1, 1, 0,
         0, 1, 0, 1, 0, 1, 0, 0, 1, 1
     };
     double X_T[40];
     transposee(X, XT, 2, 20);
     double W[2], b[1];
     remptab(W, 1, 2);
     remptab(b, 1, 1);
     double A[20];
     void forward_propagation(double W[], double X[], double b[], double Z[], double A[], int n_entrees, int m){
         double WX[m];
         prodmatrix(W, X, WX, 1, 2, m);
         addition(Z, WX, b, 2, 1, m);
         sigmoidmatrix(Z, A, 1, m);
