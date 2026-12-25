function res = myFun1(x,expr)
    vec = symvar(expr);
    j = 1;
    for i = 1 : length(vec)
        while(vec(i) ~= strcat('x',num2str(j)))
            j = j + 1;
        end
        if j > length(x)
            if length(x) == 1
                j = 1;
            else
                j = mod(j,length(x));
            end
        end
        expr = subs(expr,vec(i),x(j));
    end   
    res = double(eval(expr));