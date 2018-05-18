function [c,ceq] = myCon1(x,constraints)
    ceq = [];
    c = [];
    for i = 1 : length(constraints);
        expr = constraints(i);
        vec = symvar(expr);
        j = 1;
        for k = 1 : length(vec)
            while(vec(k) ~= strcat('x',num2str(j)))
                j = j + 1;
            end
        if j > length(x)
            if length(x) == 1
                j = 1;
            else
                j = mod(j,length(x));
            end
        end
        expr = subs(expr,vec(k),x(j));
        end
        c(i) = double(eval(expr));
    end
end