
# Table of Contents



This document presents the file [eig-wave.py](./eig-wave.py). The main objective of this file is to plot Figure 1 in [1]. It also contains function useful to compute the matrix $A^{d,n}_h$ using two different approaches. The first one assemble the matrix directly from the coefficient $a^{d,n}_k$ and the second one computes $A^{d, n}_h$ as a sum of powers of the matrix  
$$ -A^{2, 2}_h = \frac{1}{h^2}\begin{pmatrix} 2 & - 1 & 0 & 0 & \dots & 0 \\
-1 & 2 & -1 & \ddots & & \vdots \\
0 & \ddots & \ddots& \ddots & \ddots& \vdots\\
\vdots&  \ddots & \ddots & \ddots & \ddots & 0 \\
\vdots & & \ddots & -1& 2& -1\\
0 & \dots & & 0 & -1 & 2 
\end{pmatrix} 
$$  

    from itertools import combinations
    import numpy as np
    import matplotlib.pyplot as plt
    import math

The function `b` computes the coefficients for the high order finite difference approximations of even order derivatives. This function employs the equation (2.4) in Lemma 2.2 from [1] for the computation of the coefficients $b^{d, n}_k$.  

    def b(d, n, k):
        '''
        The function b(d, n, k) computes the coefficients
        for the high order finite difference 
        approximations of even order derivatives.
        ''' 
        r = (n - 2 ) // 2
        m = (d + n - 2) // 2
        p_k = [i**2 for i in range(1, m + 1) if i != k]
        if r == 0:
            e_r = 1
        else:
            e_r = sum(np.prod(comb) for comb in combinations(p_k, r))
        if abs(k) <= m and k != 0:
            coef = (-1)**(d // 2 + k) * math.factorial(d) * e_r  / (
                math.factorial(m - k) * math.factorial(m + k))
            return coef
        else:
            return 0

    def a(d, n, k):
        '''
        The function =a(d ,n, k)= simply returns the symmetric version
        of the coefficient b(d, n, k)
        '''
        if k != 0:
            return b(d, n, abs(k))
        else:
            S = 0
            m = (d + n - 2) // 2
            for i in range(1, m + 1):
                S += b(d, n, i)
            return -2 * S

The function `eig_laplacian` computes the eigenvalues $\lambda_k$ of the matrix $-A^{2,2}_h$ discretizing the one-dimensional Dirichlet Laplacian in $(0,1)$ on a uniform grid formed by $N$ points. More exactly:  
$$\lambda_k = \frac{4}{h^2} \sin^2 \left( \frac{k \pi h}{2} \right).$$  

    def  eig_laplacian(N):
        '''
        Returns the eigenvalues of the 1d order 2 finite-differences
        discretization of the 1d Laplacian with Dirichlet boundaries.
        '''
        h= 1 / (N + 1) 
        k =np.arange(1, N + 1)
        return 4 / h**2 * np.sin(k * np.pi * h / 2)**2

The function `A_matrix` constructs the matrix $A^{d,n}_h$ following relation (3.6).  

    def A_matrix(d, n, N):
        '''
        Constructs the finite difference matrix $A^{d,n}_h$
        for derivative order d and accuracy order n.
        '''
    
        h = 1 / (N + 1)
        A = np.zeros((N, N))
    
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                A[i - 1, j - 1]= (a(d, n, j - i)
                                  - a(d, n, -(i + j))
                                  - a(d, n, 2 * (N + 1) - (i + j)))
        A = A / h**d
        return A

The function `A_sum` constructs the matrix $A^{d,n}_h$ following Corollary 3.3:  
$$
    A^{d,n}_h = \sum_{j = 0}^{(n-2)/2} a^{d, 2(j+1)}_{\frac{d}{2}+j} h^{2j} (A^{2,2}_h)^{\frac{d}{2} + j}.
  $$  

    def A_sum(d, n, N):
        r'''
        A_sum constructs $A^{d,n}_h$ as a finite sum of powers of the standard Laplacian matrix $A^{2,2}_h$:
        $A^{d,n}_h = \sum_{j=0}^{(n-2)/2} a_{d/2+j}^{d,2(j+1)}  h^{2j} (A^{2,2})^{d/2+j}_h$
        '''
        A_2_2 = A_matrix(2, 2, N)
        A = np.zeros((N, N))
        h = 1 / (N + 1)
    
        for j in range(0, n // 2):
            coef = a(d, 2 * (j + 1), d // 2 + j)
            A += coef * h**(2 * j) * np.linalg.matrix_power(A_2_2, d // 2 + j)
    
        return A

The following `eig` function computes the eigenvalues of the finite-differences matrix  

-   $-A^{d,n}_h$ if $d$ is not a multiple of 4
-   $A^{d,n}_h$ if $d$ is a multiple of 4

as follows:  
$$
\lambda_k^{(d,n)} = \sum_{j=0}^{(n-2)/2} (-1)^j  a_{d/2+j}^{d,2(j+1)} a_i^{d,2(j+1)} h^{2j} (\lambda_k^{(2)})^{d/2+j},
$$  
where $\lambda_k$ are the eigenvalues of the matrix $-A^{2,2}_h$.  

    def eig(d, n, N):
      r'''
      Computes the eigenvalues of the finite difference operator
      -A^{d,n}_h (for d = 2m with odd m)
      or of the operator $A^{d, n}_h$ (for d = 2m with even m)
      as follows
    
       \lambda_k^{(d,n)} = \sum_{j=0}^{(n-2)/2} (-1)^j  a_{d/2+j}^{d,2(j+1)}
      a_i^{d,2(j+1)} h^{2j} (\lambda_k^{(2)})^{d/2+j}
    
      where \lambda_k are the eigevalues of $-A^{2,2}_h$
      '''
    
      h = 1 / (N + 1)
      lambda_2 = eig_laplacian(N)
      eigv = np.zeros(N)
    
      for j in range(0, n // 2):
          coef = a(d, 2 * (j + 1), d // 2 + j)
          eigv += (-1)**j * coef * h**(2 * j) * lambda_2**(d // 2 + j)
    
      return eigv

The following code produce the Figure 1 in [1]. Changing `d` to $d=4$ and updating the form of the exact eigenvalues $\mu_k$, we obtain Figure 2.  

    d = 2   # derivative order
    n = 10  # scheme order
    N = 10  # number of grid points
    
    r'''
    Plotting eigenvalue distributions and comparing them with the asymptotic relation:
          \lambda_k  ~  (\pi*k)**d
    
    This produce the Figure 1 in [1].
    '''
    
    lambda_2 = eig_laplacian(N)
    k = np.arange(1, N + 1)
    
    plt.figure(figsize = (8, 6)) 
    plt.loglog(k, np.pi**2 * k**2,
               color = 'darkblue',
               marker = '>',
               linestyle = '-',
               label=r'$\pi^2 k^2$')
    
    plt.loglog(k, eig(d, 2, N),
               color = 'lightseagreen',
               marker ='*',
               linestyle = '--',
               label = r'$\lambda_{k}^2$')
    
    plt.loglog(k, eig(d, 4, N),
               color = 'red',
               marker = 'd',
               linestyle = '--',
               label = r'$\lambda_{k}^4$')
    
    plt.loglog(k, eig(d, 6, N),
               color = 'green',
               marker ='s',
               linestyle = '--',
               label = r'$\lambda_{k}^6$')
    
    plt.loglog(k, eig(d, 8, N),
               color = 'magenta',
               marker = 'o',
               linestyle ='--',
               label = r'$\lambda_{k}^8$')
    
    plt.xlabel(f'$k$')
    plt.ylabel(f'Eigenvalues', fontsize = 14)
    plt.legend()
    plt.title(r'$\lambda^n_k$')
    #plt.show()
    'lambda-nk.png'

![img](lambda-nk.png)  

