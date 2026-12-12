#include <stdio.h>
#include "../include/maths.h"
#include <stdlib.h>

int main(void){

    double X[60];
    /*Dimensions de X 2*30 avec i = 2 et j = 30*/
    double W[16];
    /*Dimensions de W 8*2 avec i = 8 et j = 2*/
    double WX[8*30];
    /*Les dimensions de WX sont visibles*/
    double Z[8*30];
    /*Dimensions similaires a WX*/
    double b[8];
    /*Ses dimensions sont 8*1*/
    double A[8*30];

    remptab(X, 2, 30);
    remptab(W, 8, 2);
    remptab(b, 8, 1);

    prodmatrix(W, X, WX, 8, 2, 30);
    addition(Z, WX, b, 1, 8, 30);
    sigmoidmatrix(Z, A, 8, 30);


   printt(X, 2, 30);
   printf("                                                                    \n");
   printt(W, 8, 2);
   printf("                                                                    \n");
   printt(b, 8, 1);
   printf("                                                                    \n");
   printt(WX, 8, 30);
   printf("                                                                    \n");
   printt(Z, 8, 30);
   printf("                                                                    \n");
   printt(A, 8, 30);
   printf("                                                                    \n");


   /*Essaie de la Transposee*/

   double XYZ[30] = {
        1,  2,  3,  4,  5,  6,
        7,  8,  9, 10, 11, 12, 
        13, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30
    };
   double XYZ_T[30];
   printt(XYZ, 5, 6);
   printf("XYZ avant \n");
   transposee(XYZ, XYZ_T, 5, 6);
   printt(XYZ_T, 6, 5);
   printf("XYZ apres\n");
}
