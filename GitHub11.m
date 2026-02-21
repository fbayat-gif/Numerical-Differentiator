%% This MATLAB code generates Fig. 2 of the paper titled 
%% "Adaptive Regularization Parameter Selection for Discrete Numerical Differentiation of Noisy Signals" 
%% written by Dr. Farshad MERRIKH-BAYAT
clear all

lam = logspace(-10,-4,200); % lambda_min = 10^-10, lambda_max = 10^-4
                            % The search for lambda_opt will be done among
                            % the values in "lam". You can set lam to a desired
                            % scaler and uncomment the designated lines below. 

T = 0.01;       % Sampling period

t2 = [0:T:8]';  % t2 contains the entire time samples 
                % (the vector containing the time samples of the sliding
                % window will be denoted as t in the following)

for j=1:length(t2)  % Definition of z(t) (noise-free signal) used in Example 1
    if t2(j)<2
        z(j,1) = 0.5*sin(2*pi*5*t2(j));
    elseif t2(j)>=2 && t2(j)<4
        z(j,1) = sin(2*pi*3*t2(j));
    elseif t2(j)>=4 && t2(j)<6
        z(j,1) = sin(2*pi*1*t2(j));
    elseif t2(j)>6
        z(j,1) = 2*sin(2*pi*0.5*t2(j));
    end
end

err = 0.03*randn(length(t2),1); % The measurement noise that will be added to z
z_noisy = z + err;              % Full-length noisy signal

figure(1) 
subplot(211)
plot(t2,z_noisy,'b','LineWidth',1); hold on
plot(t2(1:end-1),diff(z_noisy)/T,'c')   % Numerical derivative of noisy signal using the backward-difference method
xlabel('t')
title('(a)')

n = 100;        % Sliding window length          

%% trapezoidal integration operator with SBP-compatible boundary correction
A = tril(ones(n+1));
A(:,1) = 0.5;
A = A-0.5*diag(ones(n+1,1));
A(1,1) = -0.5;
A(1,2) = 0.5;
A = T*A;

%% trapezoidal integration operator
% A = tril(ones(n+1));
% A = A-0.5*diag(ones(n+1,1));
% A = T*A;

%% Backward-difference differentiation operator
D = (1/T) * spdiags([-ones(n+1,1), ones(n+1,1)], [0 1], n, n+1);
D(n+1,:) = zeros(1,n+1);

%% Uncomment the following line when lambda is fixed beforehand
% options = optimoptions('quadprog', 'Display', 'off');

for j=1:700
    t = t2(j:j+n);          % The time samples of the sliding window
    z_hat = z_noisy(j:j+n); % z_hat contains the samples of noisy signal in the sliding window

    for k=1:length(lam)
            
        lambda = lam(k);      % lambda is the selected regularization parameter
             
        %% uncomment the following line when lambda is a scaler and the 
        %% optimal "v" can be obtained by solving a convex quadratic optimization problem 
        % [v,fval,exitflag] = quadprog(2*lambda*(D'*D)+2*(A'*A),-2*A'*(z_hat-z_hat(1)),[],[],[],[],[],[],[],options);
      
        P = pinv(lambda*D'*D+A'*A);
        y = D*P*A.'*(z_hat-z_hat(1));
                
        q(k) = -2 * lambda * (y' * D * P * D' * D * P * A' * (z_hat-z_hat(1))) / (y'*y);
        
        vopt = pinv(lambda * D' * D + A' * A) * A' * (z_hat-z_hat(1));
    end
    
    ind = find(q==max(q),1);
    optLambda(j) = lam(ind);
    
    fprintf('j = %d, optimum lambda = %e\n',j,optLambda(j))
    if j==100 
        vv = pinv(optLambda(j) * D' * D + A' * A) * A' * (z_hat-z_hat(1));

        plot(t2(j:j+n),vv,'r','LineWidth',1)
        plot(t2(j:j+n),0.5*2*pi*5*cos(2*pi*5*t2(j:j+n)),'k','LineStyle','-.')

    elseif j==350
        vv = pinv(optLambda(j) * D' * D + A' * A) * A' * (z_hat-z_hat(1));

        plot(t2(j:j+n),vv,'r','LineWidth',1)
        plot(t2(j:j+n/2-1),2*pi*3*cos(2*pi*3*t2(j:j+n/2-1)),'k','LineStyle','-.')

        lgd = legend('noisy signal','forward difference','proposed method','exact derivative');
        lgd.AutoUpdate = 'off';
        lgd.NumColumns = 2;
        
        plot(t2(j+n/2:j+n),2*pi*1*cos(2*pi*1*t2(j+n/2:j+n)),'k','LineStyle','-.')
        plot([t2(j+n/2-1) t2(j+n/2)],[2*pi*3*cos(2*pi*3*t2(j+n/2-1)) 2*pi*1*cos(2*pi*1*t2(j+n/2))],'k','LineStyle','-.')

    elseif j==500
        vv = pinv(optLambda(j) * D' * D + A' * A) * A' * (z_hat-z_hat(1));

        plot(t2(j:j+n),vv,'r','LineWidth',1)
        plot(t2(j:j+n),2*pi*1*cos(2*pi*1*t2(j:j+n)),'k','LineStyle','--')

    elseif j==700
        vv = pinv(optLambda(j) * D' * D + A' * A) * A' * (z_hat-z_hat(1));

        plot(t2(j:j+n),vv,'r','LineWidth',1)
        plot(t2(j:j+n),2*2*pi*0.5*cos(2*pi*0.5*t2(j:j+n)),'k','LineStyle','--')
    end         
end 

subplot(212)
plot([0:length(optLambda)-1]*T+1,log10(optLambda),'b','LineWidth',1)
ylabel('log \lambda')
xlim([0 8])
xlabel('t')
grid minor
title('(b)')

