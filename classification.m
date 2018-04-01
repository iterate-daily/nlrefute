function [res,isReturnRange,lb,ub,x0] = classification(constraints,markConvex)
    if length(constraints) ~= length(markConvex)
        error('constraints and markConvex size not same','MESSSAGE'); %#ok<CTPCT>
    end
    index = 1;
    len = 0;
    vars = [];
    isReturnRange = 0;
    const = 2; %get the bound when the constraints area is not limited
    for i = 1 : length(constraints);  %choose the longest constraint as target function
        temp = symvar(constraints(i));
        vars = union(vars,temp);
        if length(char(constraints(i))) > len
            len = length(char(constraints(i)));
            index = i;
        end
    end
    sz = length(vars);
    x0 = zeros(sz,1); %init point
    f = constraints(index);
    x = sym('x',[1,sz]);
    lb = linspace(realmin('double'),realmin('double'),sz);
    ub = linspace(realmax('double'),realmax('double'),sz);
    constraints(index) = []; %delete target function from constraints
    markConvex(index) = [];
    deleteElement = [];% save bound constraint index
    count = 1;
    for i = 1 : length(constraints);
        vec = symvar(constraints(i));
        y = feval(symengine, 'symobj::tolist', vec);
        T = feval(symengine, 'Type::PolyExpr', y); 
            if feval(symengine, 'testtype', constraints(i), T) && length(vec) == 1
                poly = sym2poly(constraints(i));
                if length(poly) == 2
                    deleteElement(count) = i;
                    count = count + 1;
                    charvec = char(vec);
                    if poly(1) > 0
                        ub(str2num(charvec(2))) = -poly(2)/poly(1);
                    else
                        lb(str2num(charvec(2))) = -poly(2)/poly(1);
                    end
                end
            end
    end
    constraints_back = constraints;% constraints contain bound constraint
    constraints(deleteElement) = [];
    markConvex(deleteElement) = [];
    lb_absent_bound = find(lb == realmin('double'));
    ub_absent_bound = find(ub == realmax('double'));
    init = fmincon(@(x) 1,x0,[],[],[],[],[],[],@(x) myCon1(x,constraints_back)); 
    if isempty(lb_absent_bound) && isempty(ub_absent_bound)  % if constain all bounds
        [res,x0] = aBB(x,f,constraints,lb,ub,vars,init);               %type one
    else
        %get init point in area      
            nonconvex = find(markConvex == 0);
            if length(nonconvex) == length(markConvex)         %type five every constraint in constraints is nonconvex
                isReturnRange = 1;
                for i = 1 : length(lb_absent_bound)
                    index_absent = lb_absent_bound(i);
                    lb(index_absent) = init(index_absent) - const;
                end
                for i = 1 : length(ub_absent_bound)
                    index_absent = ub_absent_bound(i);
                    ub(index_absent) = init(index_absent) + const;
                end
                [res,x0] = aBB(x,f,constraints,lb,ub,vars); 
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
                [res,x0] = aBB(x,f,constraints,lb,ub,vars); 
                end
            end        
    end
end