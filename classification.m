function [res,isReturnRange,lb,ub,x0] = classification(constraints)
    vars = [];
    isReturnRange = 0;
    const = 2; %set the bound when the constraints area is not limite 
    while isempty(symvar(constraints(length(constraints))))
        constraints(length(constraints)) = [];
    end
    for i = 1 : length(constraints);
        vec = symvar(constraints(i));
        vars = union(vars,vec); 
    end
    f = constraints(length(constraints));
    constraints(length(constraints)) = [];
    markConvex = zeros(length(constraints),1); 
    sz = length(vars);  % numbers of variables
    x0 = ones(sz,1); %init point
    lb = linspace(-realmax('double'),-realmax('double'),sz);
    ub = linspace(realmax('double'),realmax('double'),sz);
    deleteElement = [];% save bound constraint index
    count = 1;
    for i = 1 : length(constraints);
        vec = symvar(constraints(i));
        if isConvex(constraints(i))
            markConvex(i) = 1;
            if length(vec) == 1
                poly = sym2poly(constraints(i));
                if length(poly) == 2         %linear constraint
                    deleteElement(count) = i;
                    count = count + 1;
                    charvec = char(vec);
                    tmpIndexForPoly = str2num(charvec(2));
                    if tmpIndexForPoly > sz
                        if sz == 1
                            tmpIndexForPoly = 1;
                        else
                            tmpIndexForPoly = mod(tmpIndexForPoly);
                        end
                    end
                    if poly(1) > 0
                        ub(tmpIndexForPoly) = min(-poly(2)/poly(1),ub(tmpIndexForPoly));
                    else
                        lb(tmpIndexForPoly) = max(-poly(2)/poly(1),lb(tmpIndexForPoly));
                    end
                end
            end
        end
    end
    x = sym('x',[1,sz]);   
    %if the problem is convex optimization,direct compute global minimum
    if sum(markConvex) == length(markConvex) && isConvex(f)
         isReturnRange = 0;
        [x,sol] = fmincon(@(x) myFun1(x,f),x0,[],[],[],[],[],[],@(x) myCon1(x,constraints));
        x0 = x;
        if(sol > 0)
            res = 'unsat';
        else
            res = 'sat';
        end
        return;
    end

    constraints_back = constraints;% constraints contain bound constraint
    constraints(deleteElement) = [];
    markConvex(deleteElement) = [];
    [init,fval,exitflag] = fmincon(@(x) 1,x0,[],[],[],[],lb,ub,@(x) myCon1(x,constraints));
    if exitflag < 0
        res = 'unknown';
        return;
    end
    lb_absent_bound = find(lb == realmin('double'));
    ub_absent_bound = find(ub == realmax('double'));
    if isempty(lb_absent_bound) && isempty(ub_absent_bound)  % if constain all bounds,use aBB directly
%         constraints
%         f
%         lb
%         ub
%         vars
        [res,x0] = aBB(x,f,constraints,lb,ub,vars,init);               %type one
    else
        %get init point in area      
            nonconvex = find(markConvex == 0);
            if length(nonconvex) == length(markConvex)         %type four every constraint in constraints is nonconvex
                isReturnRange = 1;
                for i = 1 : length(lb_absent_bound)
                    index_absent = lb_absent_bound(i);
                    lb(index_absent) = init(index_absent) - const;
                end
                for i = 1 : length(ub_absent_bound)
                    index_absent = ub_absent_bound(i);
                    ub(index_absent) = init(index_absent) + const;
                end
                [res,x0] = aBB(x,f,constraints,lb,ub,vars,init); 
            else
                constraints(nonconvex) = [];
                markConvex(nonconvex) = [];
                if markConvex == ones(length(markConvex),1)          %if constraints is convex
                for i = 1 : length(lb_absent_bound)
                    index_absent = lb_absent_bound(i);           %absent variable
                    [x,fval,exitflag] = fmincon(@(x) myFun2(x,index_absent),x0,[],[],[],[],[],[],@(x) myCon1(x,constraints_back))
                    if(exitflag ~= -3)                           %type two if area is limited
                        lb(index_absent) = fval;
                    else                                          %type three if area is not limited
                        isReturnRange = 1;
                        if(isempty(find(ub_absent_bound == index_absent)))   % have upper bound for the same variable
                            lb(index_absent) = ub(index_absent) - 2*const;
                        else
                            lb(index_absent) = init(index_absent) - const;
                            ub(index_absent) = init(index_absent) + const;
                            ub_absent_bound(find(ub_absent_bound == index_absent)) = [];
                        end
                    end
                end           
                for i = 1 : length(ub_absent_bound)
                    index_absent = ub_absent_bound(i);
                    [x,fval,exitflag] = fmincon(@(x) myFun2(x,index_absent*-1),x0,[],[],[],[],[],[],@(x) myCon1(x,constraints_back))
                    if(exitflag ~= -3)                          
                        ub(index_absent) = fval;
                    else                                          
                        isReturnRange = 1;
                        if(isempty(find(lb_absent_bound == index_absent)))   % have lower bound for the same variable
                            ub(index_absent) = lb(index_absent) + 2*const;
                        else
                            lb(index_absent) = init(index_absent) - const;
                            ub(index_absent) = init(index_absent) + const;
                            lb_absent_bound(find(lb_absent_bound == index_absent)) = [];
                        end
                    end
                end
                [res,x0] = aBB(x,f,constraints,lb,ub,vars,init); 
                end
            end        
    end
end