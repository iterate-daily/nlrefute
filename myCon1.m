function [c,ceq] = mycon(x,constraints,size)
    ceq = []; 
    for i = 1 : length(constraints);
        expr = constraints(i);
        vec = symvar(expr);
        j = 1;
        for k = 1 : length(vec)
            while(vec(k) ~= strcat('x',num2str(j)))
                j = j + 1;
            end
        expr = subs(expr,vec(k),x(j));
        end
        c(i) = double(expr);
    end
end