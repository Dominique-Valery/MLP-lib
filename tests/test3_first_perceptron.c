#include <stdio.h>
#include "../include/maths.h"
#include <stdlib.h>

void forward_propagation(double W[], double X[], double b[], double Z[], double A[], int n_entrees, int m){
     double WX[m];
     prodmatrix(W, X, WX, 1, n_entrees, m);
     addition(Z, WX, b, 1, 1, m);
     sigmoidmatrix(Z, A, 1, m);
   }

void back_propagation(double A[], double Y[], double dW[], double db[], double X_T[], int n_entrees, int m){
    double dZ[m];
    double inv_m = 1.0/m;
    soustraction(dZ, A, Y, 2, 1, m);
    prodmatrix(dZ, X_T, dW, 1, m, n_entrees);
    multiplication(dW, dW, &inv_m, 0, 1, n_entrees);
    db[0] = somme(dZ, 1, m)/m;
}

void update(double W[], double b[], double dW[], double db[], int n_entrees, double learning_rate){
    multiplication(dW, dW, &learning_rate, 0, 1, n_entrees);
    soustraction(W, W, dW, 2, 1, n_entrees);

    multiplication(db, db, &learning_rate, 0, 1, 1);
    soustraction(b, b, db, 2, 1, 1);
}

void perceptron(double W[], double b[], double X[], double Z[], double Y[], int n_entrees, int m, double learning_rate, double A[], double X_T[], double dW[], double db[]){
    int a = 0;
    int n = 0;
    double Loss[10];
    for (int i = 0; i < 1000; i++){
       forward_propagation(W, X, b, Z, A, n_entrees, m);
       back_propagation(A, Y, dW, db, X_T, n_entrees, m);
       a++;
       if (a == 100){
           Loss[n] = loglossmatrix(A, Y, 1, m);
           a = 0;
           n++;
       }
       update(W, b, dW, db, n_entrees, learning_rate);
     }
     printt(Loss, 1, 10);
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
     transposee(X, X_T, 2, 20);
     double W[2], b[1];
     remptab(W, 1, 2);
     remptab(b, 1, 1);

     printf("Les poids sont W1 = %f, W2 = %f et b = %f \n", W[0], W[1], b[0]);
     
     double A[20];
     double Z[20];
     double dW[2];
     double db[1];

     perceptron(W, b, X, Z, y, 2, 20, 0.1, A, X_T, dW, db);

     printf("Les nouveaux poids sont W1 = %f, W2 = %f et b = %f \n", W[0], W[1], b[0]);

     return 0;

}
