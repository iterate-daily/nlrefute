function a = get_a(x,f,lb,ub,size)
    h = jacobian(jacobian(f));
    eigValues = eig(h);
     for i = 1 : length(eigValues);
        [x,fval] = fmincon(@(x) myFun1(x,eigValues(i),size),lb,[],[],[],[],lb,ub);
        if (i == 1)
            a = fval;
        elseif (fval < a)
                a = fval;
        end
     end
    a = vpa(-0.5*(a));
    if a < 0
        a = 0;
    end
end